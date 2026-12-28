/**
 * @file gemm_sm120f.cu
 * @brief High-throughput Tensor Core GEMM backends for CUDA 13.4 / Blackwell sm_120f:
 *        - BF16_BASE (cuBLASLt CUDA_R_16BF, FP32 accumulation, single & strided-batched,
 *          epilogue bias fusion)
 *        - FP8_DYNAMIC (cuBLASLt E4M3/E5M2 per-tensor dynamic scaling, fused amax->scale in
 *          vectorized quant/transpose kernels, epilogue bias fusion, stream-ordered weight cache)
 *        - MXFP8_SM120F (cuBLASLt VEC32_UE8M0 128x4 swizzled block scaling with 2D-grid
 *          4-thread/block uint4/uint2 quantization, bank-conflict-free tiled transpose+MXFP8,
 *          cached beta_supported flag, epilogue bias fusion, stream-ordered weight cache,
 *          plus native sm_120f inline-PTX mma.sync.aligned.m16n8k32.kind::mxf8f6f4 microkernel)
 */

#include "udit_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace udit {

namespace {

inline bool is_aligned_bytes(const void* ptr, size_t align) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1ULL)) == 0ULL;
}

// ----------------------------------------------------------------------------
// Vectorized dynamic FP8 amax reduction & fused scale+quantization kernels
// ----------------------------------------------------------------------------
__device__ inline void atomic_max_abs_f32(float* addr, float val) {
    val = fabsf(val);
    if (!(val > 0.0f) || !isfinite(val)) return;
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) return;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

template <bool ALIGNED16>
__global__ void reduce_amax_bf16_kernel(const bf16* __restrict__ x, size_t n,
                                        float* __restrict__ amax_out) {
    __shared__ float warp_max[8];
    float local_max = 0.0f;

    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if constexpr (ALIGNED16) {
        size_t n_vec = n >> 3;
        const uint4* x_vec = reinterpret_cast<const uint4*>(x);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 v = x_vec[i];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        size_t tail_start = n_vec << 3;
        for (size_t i = tail_start + tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp_id] = local_max;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < (blockDim.x >> 5)) ? warp_max[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
        }
        if (lane == 0 && val > 0.0f) {
            atomic_max_abs_f32(amax_out, val);
        }
    }
}

/**
 * @brief Fused dynamic scale derivation + BF16->FP8 quantization.
 *        Reads amax directly from GPU memory and writes scale_out from CTA 0 thread 0,
 *        eliminating the separate compute_scale_from_amax_kernel<<<1, 1>>> launch.
 */
template <typename Fp8T, bool ALIGNED>
__global__ void quantize_bf16_to_fp8_kernel(const bf16* __restrict__ x, Fp8T* __restrict__ out,
                                            size_t n, const float* __restrict__ amax_ptr,
                                            float* __restrict__ scale_out, float fp8_max,
                                            float* __restrict__ next_amax_zero = nullptr) {
    float a = amax_ptr[0];
    float scale = (isfinite(a) && a > 1e-12f) ? fmaxf(a / fp8_max, 1e-12f) : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (scale_out != nullptr) scale_out[0] = scale;
        if (next_amax_zero != nullptr) next_amax_zero[0] = 0.0f;
    }
    float inv_scale = 1.0f / scale;

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (ALIGNED) {
        size_t n_vec = n >> 3;
        if (idx < n_vec) {
            uint4 v = reinterpret_cast<const uint4*>(x)[idx];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            constexpr __nv_fp8_interpretation_t kInterp =
                std::is_same_v<Fp8T, fp8_e4m3> ? __NV_E4M3 : __NV_E5M2;
            float2 f0 = __bfloat1622float2(p2[0]);
            float2 f1 = __bfloat1622float2(p2[1]);
            float2 f2 = __bfloat1622float2(p2[2]);
            float2 f3 = __bfloat1622float2(p2[3]);
            __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(
                make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, kInterp);
            __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(
                make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, kInterp);
            __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
                make_float2(f2.x * inv_scale, f2.y * inv_scale), __NV_SATFINITE, kInterp);
            __nv_fp8x2_storage_t q3 = __nv_cvt_float2_to_fp8x2(
                make_float2(f3.x * inv_scale, f3.y * inv_scale), __NV_SATFINITE, kInterp);
            reinterpret_cast<uint2*>(out)[idx] = make_uint2(
                static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
            return;
        }
        size_t tail = (n_vec << 3) + (idx - n_vec);
        if (tail < n) {
            float v = fminf(fmaxf(__bfloat162float(x[tail]) * inv_scale, -fp8_max), fp8_max);
            out[tail] = Fp8T(v);
        }
    } else {
        if (idx < n) {
            float v = fminf(fmaxf(__bfloat162float(x[idx]) * inv_scale, -fp8_max), fp8_max);
            out[idx] = Fp8T(v);
        }
    }
}

/**
 * @brief High-occupancy 32x32 tiled transpose + FP8 quantization: src[R, C] -> dst[C, R].
 *        Uses 256 threads (32x8, 4 rows/thread), bank-conflict-free SMEM tile[32][36],
 *        packed uint32_t (4x FP8) global stores when R % 4 == 0 and 4B aligned,
 *        and folds amax->scale derivation directly into the kernel.
 */
template <typename Fp8T, bool PACKED_OUT4>
__global__ void transpose_quantize_bf16_to_fp8_kernel(const bf16* __restrict__ src,
                                                      Fp8T* __restrict__ dst, int R, int C,
                                                      const float* __restrict__ amax_ptr,
                                                      float* __restrict__ scale_out,
                                                      float fp8_max) {
    // 36-byte row stride (multiple of 4, odd multiple of 4B banks -> 9) gives 0 bank conflicts
    __shared__ Fp8T tile[32][36];

    float a = amax_ptr[0];
    float scale = (isfinite(a) && a > 1e-12f) ? fmaxf(a / fp8_max, 1e-12f) : 1.0f;
    if (scale_out != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 &&
        threadIdx.y == 0) {
        scale_out[0] = scale;
    }
    float inv_scale = 1.0f / scale;

    int tx = threadIdx.x;  // 0..31
    int ty = threadIdx.y;  // 0..7
    int c = blockIdx.x * 32 + tx;

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int lr = ty + step * 8;
        int r = blockIdx.y * 32 + lr;
        if (r < R && c < C) {
            float v = __bfloat162float(src[static_cast<size_t>(r) * C + c]) * inv_scale;
            v = fminf(fmaxf(v, -fp8_max), fp8_max);
            tile[lr][tx] = Fp8T(v);
        }
    }
    __syncthreads();

    if constexpr (PACKED_OUT4) {
        // 256 threads write 32 rows x 8 uint32_t cols = 256 uint32_t (4x 32B sectors per warp)
        int out_lc4 = tx & 7;               // 0..7 -> 4 contiguous cols along R
        int out_lr = ty * 4 + (tx >> 3);    // 0..31 -> output row along C
        int out_r = blockIdx.x * 32 + out_lr;
        int out_c = blockIdx.y * 32 + (out_lc4 << 2);
        if (out_r < C && out_c < R) {
            int base_lc = out_lc4 << 2;
            Fp8T pack[4];
            pack[0] = tile[base_lc + 0][out_lr];
            pack[1] = tile[base_lc + 1][out_lr];
            pack[2] = tile[base_lc + 2][out_lr];
            pack[3] = tile[base_lc + 3][out_lr];
            uint32_t v4;
            std::memcpy(&v4, pack, sizeof(v4));
            *reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(out_r) * R + out_c) = v4;
        }
    } else {
        int out_c = blockIdx.y * 32 + tx;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int out_lr = ty + step * 8;
            int out_r = blockIdx.x * 32 + out_lr;
            if (out_r < C && out_c < R) {
                dst[static_cast<size_t>(out_r) * R + out_c] = tile[tx][out_lr];
            }
        }
    }
}

/**
 * @brief 2D-grid vectorized MXFP8 E4M3 quantization + cuBLASLt 128x4 swizzled UE8M0 scales.
 *        4 threads per 32-element scaling block (uint4 16B load = 8 BF16s, only 2 warp shuffles,
 *        uint2 8B store = 8 FP8s when aligned), zero integer div/mod per thread.
 */
template <bool ALIGNED>
__global__ void quantize_mxfp8_swizzled_kernel(const bf16* __restrict__ x,
                                               fp8_e4m3* __restrict__ q_out,
                                               uint8_t* __restrict__ sf_swizzled, int rows, int K) {
    int k_blocks = K >> 5;
    int num_tile_cols = (k_blocks + 3) >> 2;

    int tx_global = blockIdx.x * blockDim.x + threadIdx.x;
    int kb = tx_global >> 2;    // 4 threads per 32-element MXFP8 block
    int sub_lane = tx_global & 3;  // 0..3 -> 8 contiguous elements
    int k_off = (kb << 5) + (sub_lane << 3);
    bool k_valid = (kb < k_blocks);

    // Round row bound up to blockDim.y so all warps execute identical shuffle counts
    int r_limit = ((rows + static_cast<int>(blockDim.y) - 1) / static_cast<int>(blockDim.y)) *
                  static_cast<int>(blockDim.y);
    int r_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);

    for (int r = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         r < r_limit; r += r_stride) {
        bool valid = k_valid && (r < rows);
        float vals[8];
        float amax = 0.0f;
        size_t elem_off = static_cast<size_t>(r) * K + k_off;

        if (valid) {
            if constexpr (ALIGNED) {
                uint4 raw = *reinterpret_cast<const uint4*>(x + elem_off);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                float2 f0 = __bfloat1622float2(p2[0]);
                float2 f1 = __bfloat1622float2(p2[1]);
                float2 f2 = __bfloat1622float2(p2[2]);
                float2 f3 = __bfloat1622float2(p2[3]);
                vals[0] = f0.x;
                vals[1] = f0.y;
                vals[2] = f1.x;
                vals[3] = f1.y;
                vals[4] = f2.x;
                vals[5] = f2.y;
                vals[6] = f3.x;
                vals[7] = f3.y;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = __bfloat162float(x[elem_off + i]);
                }
            }
            float m01 = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                              fmaxf(fabsf(vals[2]), fabsf(vals[3])));
            float m23 = fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])),
                              fmaxf(fabsf(vals[6]), fabsf(vals[7])));
            amax = fmaxf(m01, m23);
        }

        // 4-thread subgroup reduction (2 shuffles; valid is uniform across every 4-thread group)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

        if (valid) {
            uint8_t e = encode_ue8m0_from_amax(amax);
            float inv_scale = decode_ue8m0_inv(e);

            if constexpr (ALIGNED) {
                __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[0] * inv_scale, vals[1] * inv_scale), __NV_SATFINITE,
                    __NV_E4M3);
                __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[2] * inv_scale, vals[3] * inv_scale), __NV_SATFINITE,
                    __NV_E4M3);
                __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[4] * inv_scale, vals[5] * inv_scale), __NV_SATFINITE,
                    __NV_E4M3);
                __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[6] * inv_scale, vals[7] * inv_scale), __NV_SATFINITE,
                    __NV_E4M3);
                *reinterpret_cast<uint2*>(q_out + elem_off) = make_uint2(
                    static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                    static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q_out[elem_off + i] = fp8_e4m3(fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f));
                }
            }

            if (sub_lane == 0) {
                size_t sf_off = mxfp8_sf_swizzle_offset(r, kb, num_tile_cols);
                sf_swizzled[sf_off] = e;
            }
        }
    }
}

/**
 * @brief Tiled 32x32 transpose + MXFP8 E4M3 quantization with 128x4 swizzled UE8M0 scales:
 *        src[R, C] -> dst_t[C, R] + sf_swizzled[C, R/32]. Requires R % 32 == 0, C % 32 == 0.
 *        Grid: (C/32, R/32), Block: 256 threads (8 warps, each warp quantizes 4 transposed rows).
 *        Uses tile[32][34] (68B = 17 banks/row) to eliminate 2-way BF16 SMEM bank conflicts.
 */
__global__ void transpose_quantize_mxfp8_swizzled_kernel(const bf16* __restrict__ src,
                                                         fp8_e4m3* __restrict__ q_out,
                                                         uint8_t* __restrict__ sf_swizzled, int R,
                                                         int C) {
    __shared__ bf16 tile[32][34];
    int c_base = blockIdx.x * 32;
    int kb = blockIdx.y;  // 32-element block index along R (output K dim)
    int r_base = kb * 32;
    int tid = threadIdx.x;  // 0..255

    // Cooperative coalesced load of [32_r, 32_c] into shared memory
    int ld_c = tid & 31;
    int ld_r0 = tid >> 5;  // 0..7
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int lr = ld_r0 + step * 8;
        tile[lr][ld_c] = src[static_cast<size_t>(r_base + lr) * C + (c_base + ld_c)];
    }
    __syncthreads();

    // Each warp quantizes 4 output rows (32 elements along R per warp via lane 0..31)
    int warp_id = tid >> 5;  // 0..7
    int lane = tid & 31;     // 0..31 -> element along R (output K)
    int k_blocks = R >> 5;
    int num_tile_cols = (k_blocks + 3) >> 2;

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        int lc = warp_id * 4 + sub;
        int out_r = c_base + lc;
        float v = __bfloat162float(tile[lane][lc]);
        float amax = fabsf(v);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
        }
        uint8_t e = encode_ue8m0_from_amax(amax);
        float inv_scale = decode_ue8m0_inv(e);
        float scaled = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
        q_out[static_cast<size_t>(out_r) * R + (r_base + lane)] = fp8_e4m3(scaled);
        if (lane == 0) {
            sf_swizzled[mxfp8_sf_swizzle_offset(out_r, kb, num_tile_cols)] = e;
        }
    }
}

/**
 * @brief Quantize BF16 [rows, K] into MXFP8 E4M3 [rows, K] + linear [rows, K/32] UE8M0 scales
 *        for the standalone Blackwell sm_120f inline-PTX mxf8f6f4 microkernel.
 */
__global__ void quantize_mxfp8_linear_kernel(const bf16* __restrict__ x,
                                             fp8_e4m3* __restrict__ q_out,
                                             uint8_t* __restrict__ sf_linear, int rows, int K) {
    int k_blocks = K >> 5;
    int block_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (block_idx >= rows * k_blocks) return;

    int r = block_idx / k_blocks;
    int kb = block_idx % k_blocks;
    int k = (kb << 5) + lane;

    float v = __bfloat162float(x[static_cast<size_t>(r) * K + k]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }

    uint8_t e = encode_ue8m0_from_amax(amax);
    float inv_scale = decode_ue8m0_inv(e);
    float scaled = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
    q_out[static_cast<size_t>(r) * K + k] = fp8_e4m3(scaled);

    if (lane == 0) {
        sf_linear[static_cast<size_t>(r) * k_blocks + kb] = e;
    }
}

// ----------------------------------------------------------------------------
// Vectorized bias-add, AXPY, and 2D-block dbias reduction kernels
// ----------------------------------------------------------------------------
__global__ void add_bias_row_major_vec8_kernel(bf16* __restrict__ Y,
                                               const bf16* __restrict__ bias, int M, int N) {
    int n_vec = N >> 3;
    int col_vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_vec >= n_vec) return;

    uint4 bv = reinterpret_cast<const uint4*>(bias)[col_vec];
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);

    int row_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int row = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         row < M; row += row_stride) {
        uint4* y_ptr = reinterpret_cast<uint4*>(Y + static_cast<size_t>(row) * N) + col_vec;
        uint4 yv = *y_ptr;
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            yp[k] = __hadd2(yp[k], bp[k]);
        }
        *y_ptr = yv;
    }
}

__global__ void add_bias_row_major_kernel(bf16* __restrict__ Y, const bf16* __restrict__ bias,
                                          int M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * N;
    if (idx < total) {
        int col = static_cast<int>(idx % N);
        Y[idx] = __float2bfloat16(__bfloat162float(Y[idx]) + __bfloat162float(bias[col]));
    }
}

inline void launch_add_bias_row_major(CudaContext& ctx, bf16* Y, const bf16* bias_opt, int M,
                                      int N) {
    if (bias_opt == nullptr || M <= 0 || N <= 0) return;
    bool aligned16 = ((N & 7) == 0) && is_aligned_bytes(Y, 16) && is_aligned_bytes(bias_opt, 16);
    if (aligned16) {
        int n_vec = N >> 3;
        unsigned bx = 16;
        while (bx < static_cast<unsigned>(n_vec) && bx < 256U) bx <<= 1;
        unsigned by = 256U / bx;
        unsigned gx = static_cast<unsigned>(ceil_div(static_cast<size_t>(n_vec), bx));
        unsigned gy = static_cast<unsigned>(
            std::min<size_t>(ceil_div(static_cast<size_t>(M), by), 65535ULL));
        dim3 grid(gx, gy);
        dim3 blk(bx, by);
        add_bias_row_major_vec8_kernel<<<grid, blk, 0, ctx.stream>>>(Y, bias_opt, M, N);
    } else {
        size_t total = static_cast<size_t>(M) * N;
        int blocks = static_cast<int>(ceil_div(total, 256ULL));
        add_bias_row_major_kernel<<<blocks, 256, 0, ctx.stream>>>(Y, bias_opt, M, N);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

template <bool ALIGNED16>
__global__ void axpy_bf16_kernel(bf16* __restrict__ D, const bf16* __restrict__ C, float beta,
                                 size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (ALIGNED16) {
        size_t n_vec = n >> 3;
        if (idx < n_vec) {
            uint4 dv = reinterpret_cast<const uint4*>(D)[idx];
            uint4 cv = reinterpret_cast<const uint4*>(C)[idx];
            __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cv);
            __nv_bfloat162 b2 = __float2bfloat162_rn(beta);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dp[k] = __hfma2(b2, cp[k], dp[k]);
            }
            reinterpret_cast<uint4*>(D)[idx] = dv;
            return;
        }
        size_t tail = (n_vec << 3) + (idx - n_vec);
        if (tail < n) {
            D[tail] = __float2bfloat16(__bfloat162float(D[tail]) + beta * __bfloat162float(C[tail]));
        }
    } else {
        if (idx < n) {
            D[idx] = __float2bfloat16(__bfloat162float(D[idx]) + beta * __bfloat162float(C[idx]));
        }
    }
}

inline void launch_axpy_bf16(CudaContext& ctx, bf16* D, const bf16* C, float beta, size_t total) {
    if (total == 0) return;
    if (is_aligned_bytes(D, 16) && is_aligned_bytes(C, 16)) {
        size_t work = (total >> 3) + (total & 7ULL);
        axpy_bf16_kernel<true><<<static_cast<int>(ceil_div(work, 256ULL)), 256, 0, ctx.stream>>>(
            D, C, beta, total);
    } else {
        axpy_bf16_kernel<false><<<static_cast<int>(ceil_div(total, 256ULL)), 256, 0, ctx.stream>>>(
            D, C, beta, total);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

/**
 * @brief Single-pass 2D block reduction for dbias when gridDim.y == 1 (small M).
 *        Block: (32 cols, 8 row-warps). Coalesced reads along N.
 */
__global__ void reduce_dbias_single_pass_kernel(const bf16* __restrict__ dY,
                                                bf16* __restrict__ dbias, int M, int N,
                                                bool accumulate) {
    __shared__ float smem[8][32];
    int col = blockIdx.x * 32 + threadIdx.x;
    int ty = threadIdx.y;

    float sum = 0.0f;
    if (col < N) {
        for (int m = ty; m < M; m += 8) {
            sum += __bfloat162float(dY[static_cast<size_t>(m) * N + col]);
        }
    }
    smem[ty][threadIdx.x] = sum;
    __syncthreads();

    if (ty == 0 && col < N) {
        float total = smem[0][threadIdx.x] + smem[1][threadIdx.x] + smem[2][threadIdx.x] +
                      smem[3][threadIdx.x] + smem[4][threadIdx.x] + smem[5][threadIdx.x] +
                      smem[6][threadIdx.x] + smem[7][threadIdx.x];
        if (accumulate) {
            total += __bfloat162float(dbias[col]);
        }
        dbias[col] = __float2bfloat16(total);
    }
}

/**
 * @brief High-occupancy 2D block reduction for dbias: grid (ceil(N/32), grid_y), block (32, 8).
 *        Each CTA reduces its row slice in SMEM and performs a single atomicAdd per column
 *        into reusable FP32 scratch.
 */
__global__ void reduce_dbias_2d_partial_kernel(const bf16* __restrict__ dY,
                                               float* __restrict__ scratch_f32, int M, int N) {
    __shared__ float smem[8][32];
    int col = blockIdx.x * 32 + threadIdx.x;
    int ty = threadIdx.y;
    int row_start = blockIdx.y * 8 + ty;
    int row_stride = static_cast<int>(gridDim.y) * 8;

    float sum = 0.0f;
    if (col < N) {
        for (int m = row_start; m < M; m += row_stride) {
            sum += __bfloat162float(dY[static_cast<size_t>(m) * N + col]);
        }
    }
    smem[ty][threadIdx.x] = sum;
    __syncthreads();

    if (ty == 0 && col < N) {
        float total = smem[0][threadIdx.x] + smem[1][threadIdx.x] + smem[2][threadIdx.x] +
                      smem[3][threadIdx.x] + smem[4][threadIdx.x] + smem[5][threadIdx.x] +
                      smem[6][threadIdx.x] + smem[7][threadIdx.x];
        atomicAdd(scratch_f32 + col, total);
    }
}

__global__ void finalize_dbias_f32_to_bf16_kernel(const float* __restrict__ scratch_f32,
                                                  bf16* __restrict__ dbias, int N,
                                                  bool accumulate) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float v = scratch_f32[col];
    if (accumulate) {
        v += __bfloat162float(dbias[col]);
    }
    dbias[col] = __float2bfloat16(v);
}

inline void launch_reduce_dbias(CudaContext& ctx, const bf16* dY, bf16* dbias, int M, int N,
                                bool accumulate) {
    if (dbias == nullptr || N <= 0) return;
    unsigned gx = static_cast<unsigned>(ceil_div(static_cast<size_t>(N), 32ULL));
    int gy = std::min<int>(32, std::max<int>(1, (M + 63) / 64));
    dim3 blk(32, 8);
    if (gy <= 1) {
        reduce_dbias_single_pass_kernel<<<dim3(gx, 1), blk, 0, ctx.stream>>>(dY, dbias, M, N,
                                                                             accumulate);
    } else {
        float* scratch = ctx.ensure_norm_bwd_scratch(static_cast<size_t>(N));
        UDIT_CUDA_CHECK(
            cudaMemsetAsync(scratch, 0, static_cast<size_t>(N) * sizeof(float), ctx.stream));
        reduce_dbias_2d_partial_kernel<<<dim3(gx, static_cast<unsigned>(gy)), blk, 0, ctx.stream>>>(
            dY, scratch, M, N);
        int fin_blocks = static_cast<int>(ceil_div(static_cast<size_t>(N), 256ULL));
        finalize_dbias_f32_to_bf16_kernel<<<fin_blocks, 256, 0, ctx.stream>>>(scratch, dbias, N,
                                                                              accumulate);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

struct ScopedLtLayout {
    cublasLtMatrixLayout_t h = nullptr;
    ~ScopedLtLayout() {
        if (h) cublasLtMatrixLayoutDestroy(h);
    }
    ScopedLtLayout() = default;
    ScopedLtLayout(const ScopedLtLayout&) = delete;
    ScopedLtLayout& operator=(const ScopedLtLayout&) = delete;
};

struct ScopedLtDesc {
    cublasLtMatmulDesc_t h = nullptr;
    ~ScopedLtDesc() {
        if (h) cublasLtMatmulDescDestroy(h);
    }
    ScopedLtDesc() = default;
    ScopedLtDesc(const ScopedLtDesc&) = delete;
    ScopedLtDesc& operator=(const ScopedLtDesc&) = delete;
};

// ----------------------------------------------------------------------------
// cuBLASLt heuristic selection & first-miss autotuner (top-16 heuristics)
// ----------------------------------------------------------------------------
LtAlgoCacheEntry query_cublaslt_heuristic(CudaContext& ctx, cublasLtMatmulDesc_t desc,
                                          cublasLtMatrixLayout_t layA, cublasLtMatrixLayout_t layB,
                                          cublasLtMatrixLayout_t layC, cublasLtMatrixLayout_t layD,
                                          int m = 0, int n = 0, int k = 0, int batch_count = 1,
                                          float alpha = 1.0f, const void* A = nullptr,
                                          const void* B = nullptr, float beta = 1.0f,
                                          const void* C = nullptr, void* D = nullptr) {
    LtAlgoCacheEntry entry{};
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        return entry;
    }
    cublasStatus_t pref_st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.lt_workspace_bytes,
        sizeof(ctx.lt_workspace_bytes));
    if (pref_st == CUBLAS_STATUS_SUCCESS) {
        constexpr int kMaxHeur = 16;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx.cublas_lt, desc, layA, layB, layC,
                                                           layD, pref, kMaxHeur, heurs, &returned);
        if (st == CUBLAS_STATUS_SUCCESS) {
            int valid_indices[kMaxHeur];
            int num_valid = 0;
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                    heurs[i].workspaceSize <= ctx.lt_workspace_bytes) {
                    valid_indices[num_valid++] = i;
                }
            }
            if (num_valid > 0) {
                entry.valid = true;
                entry.algo = heurs[valid_indices[0]].algo;

                // Autotune across top heuristics on first miss when safe (not capturing,
                // beta==0 so D is write-only and unaliased, and problem is non-trivial).
                const uint64_t macs =
                    static_cast<uint64_t>(std::max(0, m)) * static_cast<uint64_t>(std::max(0, n)) *
                    static_cast<uint64_t>(std::max(0, k)) *
                    static_cast<uint64_t>(std::max(1, batch_count));
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusActive;
                bool can_tune = (num_valid > 1) && (beta == 0.0f) && (A != nullptr) &&
                                (B != nullptr) && (D != nullptr) && (D != A) && (D != B) &&
                                (macs >= (1ULL << 24)) &&
                                (cudaStreamIsCapturing(ctx.stream, &cap_status) == cudaSuccess) &&
                                (cap_status == cudaStreamCaptureStatusNone);
                if (can_tune) {
                    const void* c_arg = (C != nullptr) ? C : D;
                    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
                    if (cudaEventCreate(&ev_start) == cudaSuccess &&
                        cudaEventCreate(&ev_stop) == cudaSuccess) {
                        float best_ms = 1e30f;
                        bool found_exec = false;
                        int best_vi = -1;
                        constexpr int kWarmupIters = 2;
                        constexpr int kBenchTrials = 3;
                        constexpr int kItersPerTrial = 3;
                        for (int vi = 0; vi < num_valid; ++vi) {
                            const auto& cand = heurs[valid_indices[vi]].algo;
                            // Warmup executions (validate runtime support & stabilize clocks)
                            bool warm_ok = true;
                            for (int wi = 0; wi < kWarmupIters; ++wi) {
                                if (cublasLtMatmul(ctx.cublas_lt, desc, &alpha, A, layA, B, layB,
                                                   &beta, c_arg, layC, D, layD, &cand,
                                                   ctx.lt_workspace, ctx.lt_workspace_bytes,
                                                   ctx.stream) != CUBLAS_STATUS_SUCCESS) {
                                    warm_ok = false;
                                    break;
                                }
                            }
                            if (!warm_ok) continue;
                            // Take minimum over independent trials (immune to upward OS/clock jitter)
                            float cand_min_ms = 1e30f;
                            bool trial_ok = true;
                            for (int tr = 0; tr < kBenchTrials; ++tr) {
                                if (cudaEventRecord(ev_start, ctx.stream) != cudaSuccess) {
                                    trial_ok = false;
                                    break;
                                }
                                for (int it = 0; it < kItersPerTrial; ++it) {
                                    if (cublasLtMatmul(ctx.cublas_lt, desc, &alpha, A, layA, B,
                                                       layB, &beta, c_arg, layC, D, layD, &cand,
                                                       ctx.lt_workspace, ctx.lt_workspace_bytes,
                                                       ctx.stream) != CUBLAS_STATUS_SUCCESS) {
                                        trial_ok = false;
                                        break;
                                    }
                                }
                                if (!trial_ok) break;
                                if (cudaEventRecord(ev_stop, ctx.stream) != cudaSuccess ||
                                    cudaEventSynchronize(ev_stop) != cudaSuccess) {
                                    trial_ok = false;
                                    break;
                                }
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess) {
                                    if (ms < cand_min_ms) cand_min_ms = ms;
                                }
                            }
                            if (!trial_ok || cand_min_ms >= 1e29f) continue;
                            // Require >1.5% gain to replace heuristic #0 (prevents noise flips)
                            float threshold = (best_vi == 0) ? (best_ms * 0.985f) : best_ms;
                            if (!found_exec || cand_min_ms < threshold) {
                                best_ms = cand_min_ms;
                                entry.algo = cand;
                                best_vi = vi;
                                found_exec = true;
                            }
                        }
                    }
                    if (ev_stop) cudaEventDestroy(ev_stop);
                    if (ev_start) cudaEventDestroy(ev_start);
                }
            }
        }
    }
    cublasLtMatmulPreferenceDestroy(pref);
    return entry;
}

bool attach_bf16_bias_epilogue(cublasLtMatmulDesc_t desc, const bf16* bias_opt) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cudaDataType_t bias_type = CUDA_R_16BF;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                       sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_opt,
                                       sizeof(bias_opt)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
                                       sizeof(bias_type)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// cuBLASLt wrappers (with per-shape, ldd, batch-count & bias heuristic cache)
// ----------------------------------------------------------------------------
void cublaslt_bf16_matmul_ex(CudaContext& ctx, cublasOperation_t opA, cublasOperation_t opB, int m,
                             int n, int k, float alpha, const bf16* A, int lda, long long strideA,
                             const bf16* B, int ldb, long long strideB, float beta, const bf16* C,
                             int ldc, long long strideC, bf16* D, int ldd, long long strideD,
                             int batch_count, const bf16* bias_opt = nullptr,
                             bool* bias_applied_out = nullptr) {
    if (bias_applied_out) *bias_applied_out = false;

    const bf16* c_ptr = (C != nullptr) ? C : D;
    int eff_ldc = (C != nullptr) ? ldc : ldd;
    long long eff_strideC = (C != nullptr) ? strideC : strideD;
    bool separate_layC = (C != nullptr) && (eff_ldc != ldd || eff_strideC != strideD);

    ScopedLtLayout layA, layB, layC_owned, layD;
    int rowsA = (opA == CUBLAS_OP_N) ? m : k;
    int colsA = (opA == CUBLAS_OP_N) ? k : m;
    int rowsB = (opB == CUBLAS_OP_N) ? k : n;
    int colsB = (opB == CUBLAS_OP_N) ? n : k;

    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA.h, CUDA_R_16BF, rowsA, colsA, lda));
    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB.h, CUDA_R_16BF, rowsB, colsB, ldb));
    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layD.h, CUDA_R_16BF, m, n, ldd));
    cublasLtMatrixLayout_t layC = layD.h;
    if (separate_layC) {
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC_owned.h, CUDA_R_16BF, m, n, eff_ldc));
        layC = layC_owned.h;
    }

    if (batch_count > 1) {
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            layA.h, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            layA.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA)));
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            layB.h, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            layB.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB)));
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            layD.h, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
        UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
            layD.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD)));
        if (separate_layC) {
            UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
                layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
            UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
                layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &eff_strideC,
                sizeof(eff_strideC)));
        }
    }

    auto init_desc = [&](ScopedLtDesc& d) {
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescCreate(&d.h, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        UDIT_CUBLAS_CHECK(
            cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        UDIT_CUBLAS_CHECK(
            cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    };

    bool executed = false;

    // Attempt fused CUBLASLT_EPILOGUE_BIAS when requested and aligned
    const int has_beta = (beta != 0.0f) ? 1 : 0;
    if (bias_opt != nullptr && is_aligned_bytes(bias_opt, 16)) {
        LtAlgoCacheKey key_bias{0,
                                CUDA_R_16BF,
                                CUDA_R_16BF,
                                static_cast<int>(opA),
                                static_cast<int>(opB),
                                m,
                                n,
                                k,
                                lda,
                                ldb,
                                eff_ldc,
                                ldd,
                                batch_count,
                                1,
                                has_beta};
        auto it_b = ctx.lt_algo_cache.find(key_bias);
        bool skip_bias = (it_b != ctx.lt_algo_cache.end() && !it_b->second.valid);
        if (!skip_bias) {
            ScopedLtDesc desc_b;
            init_desc(desc_b);
            if (attach_bf16_bias_epilogue(desc_b.h, bias_opt)) {
                if (it_b == ctx.lt_algo_cache.end()) {
                    LtAlgoCacheEntry ne = query_cublaslt_heuristic(
                        ctx, desc_b.h, layA.h, layB.h, layC, layD.h, m, n, k, batch_count, alpha, A,
                        B, beta, c_ptr, D);
                    it_b = ctx.lt_algo_cache.emplace(key_bias, ne).first;
                }
                if (it_b->second.valid) {
                    cublasStatus_t st = cublasLtMatmul(
                        ctx.cublas_lt, desc_b.h, &alpha, A, layA.h, B, layB.h, &beta, c_ptr, layC,
                        D, layD.h, &it_b->second.algo, ctx.lt_workspace, ctx.lt_workspace_bytes,
                        ctx.stream);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        executed = true;
                        if (bias_applied_out) *bias_applied_out = true;
                    } else {
                        it_b->second.valid = false;
                    }
                }
            } else if (it_b == ctx.lt_algo_cache.end()) {
                ctx.lt_algo_cache.emplace(key_bias, LtAlgoCacheEntry{});
            }
        }
    }

    if (!executed) {
        ScopedLtDesc desc;
        init_desc(desc);
        LtAlgoCacheKey key{0,
                           CUDA_R_16BF,
                           CUDA_R_16BF,
                           static_cast<int>(opA),
                           static_cast<int>(opB),
                           m,
                           n,
                           k,
                           lda,
                           ldb,
                           eff_ldc,
                           ldd,
                           batch_count,
                           0,
                           has_beta};
        auto it = ctx.lt_algo_cache.find(key);
        if (it == ctx.lt_algo_cache.end()) {
            LtAlgoCacheEntry ne = query_cublaslt_heuristic(ctx, desc.h, layA.h, layB.h, layC,
                                                           layD.h, m, n, k, batch_count, alpha, A,
                                                           B, beta, c_ptr, D);
            it = ctx.lt_algo_cache.emplace(key, ne).first;
        }
        LtAlgoCacheEntry& entry = it->second;

        if (entry.valid) {
            cublasStatus_t st = cublasLtMatmul(ctx.cublas_lt, desc.h, &alpha, A, layA.h, B, layB.h,
                                               &beta, c_ptr, layC, D, layD.h, &entry.algo,
                                               ctx.lt_workspace, ctx.lt_workspace_bytes,
                                               ctx.stream);
            if (st == CUBLAS_STATUS_SUCCESS) {
                executed = true;
            }
        }

        if (!executed) {
            if (batch_count == 1 && c_ptr == D) {
                UDIT_CUBLAS_CHECK(cublasGemmEx(ctx.cublas, opA, opB, m, n, k, &alpha, A,
                                               CUDA_R_16BF, lda, B, CUDA_R_16BF, ldb, &beta, D,
                                               CUDA_R_16BF, ldd, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                if (c_ptr != D && beta != 0.0f) {
                    const size_t col_bytes = static_cast<size_t>(m) * sizeof(bf16);
                    if (eff_ldc == ldd &&
                        (batch_count == 1 ||
                         (eff_strideC == strideD &&
                          strideD == static_cast<long long>(n) * static_cast<long long>(ldd)))) {
                        UDIT_CUDA_CHECK(cudaMemcpyAsync(
                            D, c_ptr,
                            static_cast<size_t>(batch_count) * static_cast<size_t>(n) * ldd *
                                sizeof(bf16),
                            cudaMemcpyDeviceToDevice, ctx.stream));
                    } else {
                        for (int b_i = 0; b_i < batch_count; ++b_i) {
                            const bf16* src_b = c_ptr + static_cast<long long>(b_i) * eff_strideC;
                            bf16* dst_b = D + static_cast<long long>(b_i) * strideD;
                            UDIT_CUDA_CHECK(cudaMemcpy2DAsync(
                                dst_b, static_cast<size_t>(ldd) * sizeof(bf16), src_b,
                                static_cast<size_t>(eff_ldc) * sizeof(bf16), col_bytes,
                                static_cast<size_t>(n), cudaMemcpyDeviceToDevice, ctx.stream));
                        }
                    }
                }
                UDIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    ctx.cublas, opA, opB, m, n, k, &alpha, A, CUDA_R_16BF, lda, strideA, B,
                    CUDA_R_16BF, ldb, strideB, &beta, D, CUDA_R_16BF, ldd, strideD, batch_count,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }
}

void cublaslt_bf16_matmul(CudaContext& ctx, cublasOperation_t opA, cublasOperation_t opB, int m,
                          int n, int k, float alpha, const bf16* A, int lda, const bf16* B, int ldb,
                          float beta, bf16* C, int ldc, const bf16* bias_opt = nullptr,
                          bool* bias_applied_out = nullptr) {
    cublaslt_bf16_matmul_ex(ctx, opA, opB, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0,
                            C, ldc, 0, 1, bias_opt, bias_applied_out);
}

bool cublaslt_fp8_tn_matmul(CudaContext& ctx, cudaDataType_t typeA, cudaDataType_t typeB, int m,
                            int n, int k, const void* A_fp8, int lda, const void* B_fp8, int ldb,
                            const float* scaleA, const float* scaleB, bf16* D_bf16, int ldd,
                            bool accumulate_D, const bf16* bias_opt = nullptr,
                            bool* bias_applied_out = nullptr) {
    if (bias_applied_out) *bias_applied_out = false;

    ScopedLtLayout layA, layB, layC;
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;

    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA.h, typeA, k, m, lda));
    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB.h, typeB, k, n, ldb));
    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC.h, CUDA_R_16BF, m, n, ldd));

    auto init_desc = [&](ScopedLtDesc& d) {
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescCreate(&d.h, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        UDIT_CUBLAS_CHECK(
            cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        UDIT_CUBLAS_CHECK(
            cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                         &scaleA, sizeof(scaleA)));
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                         &scaleB, sizeof(scaleB)));
    };

    float alpha = 1.0f;
    float beta = accumulate_D ? 1.0f : 0.0f;
    const int has_beta = accumulate_D ? 1 : 0;
    bool ok = false;

    if (bias_opt != nullptr && is_aligned_bytes(bias_opt, 16)) {
        LtAlgoCacheKey key_bias{1,
                                static_cast<int>(typeA),
                                static_cast<int>(typeB),
                                static_cast<int>(opA),
                                static_cast<int>(opB),
                                m,
                                n,
                                k,
                                lda,
                                ldb,
                                ldd,
                                ldd,
                                1,
                                1,
                                has_beta};
        auto it_b = ctx.lt_algo_cache.find(key_bias);
        bool skip_bias = (it_b != ctx.lt_algo_cache.end() && !it_b->second.valid);
        if (!skip_bias) {
            ScopedLtDesc desc_b;
            init_desc(desc_b);
            if (attach_bf16_bias_epilogue(desc_b.h, bias_opt)) {
                if (it_b == ctx.lt_algo_cache.end()) {
                    LtAlgoCacheEntry ne = query_cublaslt_heuristic(
                        ctx, desc_b.h, layA.h, layB.h, layC.h, layC.h, m, n, k, 1, alpha, A_fp8,
                        B_fp8, beta, D_bf16, D_bf16);
                    it_b = ctx.lt_algo_cache.emplace(key_bias, ne).first;
                }
                if (it_b->second.valid) {
                    cublasStatus_t exec_st = cublasLtMatmul(
                        ctx.cublas_lt, desc_b.h, &alpha, A_fp8, layA.h, B_fp8, layB.h, &beta,
                        D_bf16, layC.h, D_bf16, layC.h, &it_b->second.algo, ctx.lt_workspace,
                        ctx.lt_workspace_bytes, ctx.stream);
                    if (exec_st == CUBLAS_STATUS_SUCCESS) {
                        ok = true;
                        if (bias_applied_out) *bias_applied_out = true;
                    } else {
                        it_b->second.valid = false;
                    }
                }
            } else if (it_b == ctx.lt_algo_cache.end()) {
                ctx.lt_algo_cache.emplace(key_bias, LtAlgoCacheEntry{});
            }
        }
    }

    if (!ok) {
        ScopedLtDesc desc;
        init_desc(desc);
        LtAlgoCacheKey key{1,
                           static_cast<int>(typeA),
                           static_cast<int>(typeB),
                           static_cast<int>(opA),
                           static_cast<int>(opB),
                           m,
                           n,
                           k,
                           lda,
                           ldb,
                           ldd,
                           ldd,
                           1,
                           0,
                           has_beta};
        auto it = ctx.lt_algo_cache.find(key);
        if (it == ctx.lt_algo_cache.end()) {
            LtAlgoCacheEntry ne = query_cublaslt_heuristic(ctx, desc.h, layA.h, layB.h, layC.h,
                                                           layC.h, m, n, k, 1, alpha, A_fp8, B_fp8,
                                                           beta, D_bf16, D_bf16);
            it = ctx.lt_algo_cache.emplace(key, ne).first;
        }
        LtAlgoCacheEntry& entry = it->second;
        if (entry.valid) {
            cublasStatus_t exec_st = cublasLtMatmul(
                ctx.cublas_lt, desc.h, &alpha, A_fp8, layA.h, B_fp8, layB.h, &beta, D_bf16, layC.h,
                D_bf16, layC.h, &entry.algo, ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream);
            ok = (exec_st == CUBLAS_STATUS_SUCCESS);
        }
    }

    return ok;
}

bool cublaslt_mxfp8_tn_matmul_ex(CudaContext& ctx, int m, int n, int k, const void* A_fp8, int lda,
                                 const void* B_fp8, int ldb, const uint8_t* sfA, const uint8_t* sfB,
                                 const bf16* C_opt, bf16* D_bf16, int ldd, float beta,
                                 const bf16* bias_opt = nullptr,
                                 bool* bias_applied_out = nullptr) {
    if (bias_applied_out) *bias_applied_out = false;

    ScopedLtLayout layA, layB, layC;
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;

    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA.h, CUDA_R_8F_E4M3, k, m, lda));
    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB.h, CUDA_R_8F_E4M3, k, n, ldb));
    UDIT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC.h, CUDA_R_16BF, m, n, ldd));

    auto init_desc = [&](ScopedLtDesc& d) {
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescCreate(&d.h, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        UDIT_CUBLAS_CHECK(
            cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        UDIT_CUBLAS_CHECK(
            cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                         &scale_mode, sizeof(scale_mode)));
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                                         &scale_mode, sizeof(scale_mode)));
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                         &sfA, sizeof(sfA)));
        UDIT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                         &sfB, sizeof(sfB)));
    };

    float alpha = 1.0f;
    const bf16* c_ptr = (C_opt != nullptr) ? C_opt : D_bf16;
    bool ok = false;

    // Attempt fused bias epilogue when requested (beta == 0 path in gemm_linear_fwd)
    const int has_beta = (beta != 0.0f) ? 1 : 0;
    if (bias_opt != nullptr && beta == 0.0f && is_aligned_bytes(bias_opt, 16)) {
        LtAlgoCacheKey key_bias{2,
                                CUDA_R_8F_E4M3,
                                CUDA_R_8F_E4M3,
                                static_cast<int>(opA),
                                static_cast<int>(opB),
                                m,
                                n,
                                k,
                                lda,
                                ldb,
                                ldd,
                                ldd,
                                1,
                                1,
                                has_beta};
        auto it_b = ctx.lt_algo_cache.find(key_bias);
        bool skip_bias = (it_b != ctx.lt_algo_cache.end() && !it_b->second.valid);
        if (!skip_bias) {
            ScopedLtDesc desc_b;
            init_desc(desc_b);
            if (attach_bf16_bias_epilogue(desc_b.h, bias_opt)) {
                if (it_b == ctx.lt_algo_cache.end()) {
                    LtAlgoCacheEntry ne = query_cublaslt_heuristic(
                        ctx, desc_b.h, layA.h, layB.h, layC.h, layC.h, m, n, k, 1, alpha, A_fp8,
                        B_fp8, beta, D_bf16, D_bf16);
                    it_b = ctx.lt_algo_cache.emplace(key_bias, ne).first;
                }
                if (it_b->second.valid) {
                    cublasStatus_t exec_st = cublasLtMatmul(
                        ctx.cublas_lt, desc_b.h, &alpha, A_fp8, layA.h, B_fp8, layB.h, &beta, c_ptr,
                        layC.h, D_bf16, layC.h, &it_b->second.algo, ctx.lt_workspace,
                        ctx.lt_workspace_bytes, ctx.stream);
                    if (exec_st == CUBLAS_STATUS_SUCCESS) {
                        ok = true;
                        if (bias_applied_out) *bias_applied_out = true;
                    } else {
                        it_b->second.valid = false;
                    }
                }
            } else if (it_b == ctx.lt_algo_cache.end()) {
                ctx.lt_algo_cache.emplace(key_bias, LtAlgoCacheEntry{});
            }
        }
    }

    if (!ok) {
        ScopedLtDesc desc;
        init_desc(desc);
        LtAlgoCacheKey key{2,
                           CUDA_R_8F_E4M3,
                           CUDA_R_8F_E4M3,
                           static_cast<int>(opA),
                           static_cast<int>(opB),
                           m,
                           n,
                           k,
                           lda,
                           ldb,
                           ldd,
                           ldd,
                           1,
                           0,
                           has_beta};
        auto it = ctx.lt_algo_cache.find(key);
        if (it == ctx.lt_algo_cache.end()) {
            LtAlgoCacheEntry ne = query_cublaslt_heuristic(ctx, desc.h, layA.h, layB.h, layC.h,
                                                           layC.h, m, n, k, 1, alpha, A_fp8, B_fp8,
                                                           beta, D_bf16, D_bf16);
            it = ctx.lt_algo_cache.emplace(key, ne).first;
        }
        LtAlgoCacheEntry& entry = it->second;

        if (entry.valid) {
            if (beta == 0.0f || entry.beta_supported) {
                cublasStatus_t exec_st = cublasLtMatmul(
                    ctx.cublas_lt, desc.h, &alpha, A_fp8, layA.h, B_fp8, layB.h, &beta, c_ptr,
                    layC.h, D_bf16, layC.h, &entry.algo, ctx.lt_workspace, ctx.lt_workspace_bytes,
                    ctx.stream);
                if (exec_st == CUBLAS_STATUS_SUCCESS) {
                    ok = true;
                } else if (beta != 0.0f) {
                    entry.beta_supported = false;
                }
            }

            if (!ok && beta != 0.0f && !entry.beta_supported && c_ptr != D_bf16) {
                float zero = 0.0f;
                cublasStatus_t exec_st = cublasLtMatmul(
                    ctx.cublas_lt, desc.h, &alpha, A_fp8, layA.h, B_fp8, layB.h, &zero, D_bf16,
                    layC.h, D_bf16, layC.h, &entry.algo, ctx.lt_workspace, ctx.lt_workspace_bytes,
                    ctx.stream);
                if (exec_st == CUBLAS_STATUS_SUCCESS) {
                    launch_axpy_bf16(ctx, D_bf16, c_ptr, beta, static_cast<size_t>(m) * n);
                    ok = true;
                }
            }
        }
    }

    return ok;
}

inline void launch_quantize_mxfp8_swizzled(CudaContext& ctx, const bf16* src, fp8_e4m3* dst,
                                           uint8_t* sf_dst, int rows, int K) {
    if (rows <= 0 || K <= 0) return;
    int k_blocks = K >> 5;
    int threads_per_row = k_blocks << 2;  // 4 threads per 32-element scaling block
    unsigned bx = 16;
    while (bx < static_cast<unsigned>(threads_per_row) && bx < 256U) bx <<= 1;
    unsigned by = 256U / bx;
    unsigned gx = static_cast<unsigned>(ceil_div(static_cast<size_t>(threads_per_row), bx));
    unsigned gy =
        static_cast<unsigned>(std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL));
    dim3 grid(gx, gy);
    dim3 blk(bx, by);
    bool aligned = is_aligned_bytes(src, 16) && is_aligned_bytes(dst, 8);
    if (aligned) {
        quantize_mxfp8_swizzled_kernel<true>
            <<<grid, blk, 0, ctx.stream>>>(src, dst, sf_dst, rows, K);
    } else {
        quantize_mxfp8_swizzled_kernel<false>
            <<<grid, blk, 0, ctx.stream>>>(src, dst, sf_dst, rows, K);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void compute_amax_bf16(CudaContext& ctx, const bf16* src, size_t n, float* amax_slot,
                       bool zero_first = true) {
    if (zero_first) {
        UDIT_CUDA_CHECK(cudaMemsetAsync(amax_slot, 0, sizeof(float), ctx.stream));
    }
    if (is_aligned_bytes(src, 16)) {
        size_t n_vec = (n + 7ULL) >> 3;
        int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 512ULL));
        if (blocks < 1) blocks = 1;
        reduce_amax_bf16_kernel<true><<<blocks, 256, 0, ctx.stream>>>(src, n, amax_slot);
    } else {
        int blocks = static_cast<int>(std::min<size_t>(ceil_div(n, 256ULL), 512ULL));
        if (blocks < 1) blocks = 1;
        reduce_amax_bf16_kernel<false><<<blocks, 256, 0, ctx.stream>>>(src, n, amax_slot);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

template <typename Fp8T>
void quantize_tensor_from_amax(CudaContext& ctx, const bf16* src, Fp8T* dst, size_t n,
                               const float* amax_slot, float* scale_slot, float fp8_max,
                               float* next_amax_zero = nullptr) {
    bool aligned = is_aligned_bytes(src, 16) && is_aligned_bytes(dst, 8);
    if (aligned) {
        size_t work = (n >> 3) + (n & 7ULL);
        int q_blocks = std::max(1, static_cast<int>(ceil_div(work, 256ULL)));
        quantize_bf16_to_fp8_kernel<Fp8T, true><<<q_blocks, 256, 0, ctx.stream>>>(
            src, dst, n, amax_slot, scale_slot, fp8_max, next_amax_zero);
    } else {
        int q_blocks = std::max(1, static_cast<int>(ceil_div(n, 256ULL)));
        quantize_bf16_to_fp8_kernel<Fp8T, false><<<q_blocks, 256, 0, ctx.stream>>>(
            src, dst, n, amax_slot, scale_slot, fp8_max, next_amax_zero);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

template <typename Fp8T>
void quantize_tensor_dynamic(CudaContext& ctx, const bf16* src, Fp8T* dst, size_t n,
                             float* amax_slot, float* scale_slot, float fp8_max,
                             bool zero_first = true, float* next_amax_zero = nullptr) {
    compute_amax_bf16(ctx, src, n, amax_slot, zero_first);
    quantize_tensor_from_amax<Fp8T>(ctx, src, dst, n, amax_slot, scale_slot, fp8_max,
                                    next_amax_zero);
}

template <typename Fp8T>
void transpose_quantize_from_amax(CudaContext& ctx, const bf16* src, Fp8T* dst, int R, int C,
                                  const float* amax_slot, float* scale_slot, float fp8_max) {
    dim3 grid(static_cast<unsigned>((C + 31) / 32), static_cast<unsigned>((R + 31) / 32));
    dim3 block(32, 8);
    bool packed4 = ((R & 3) == 0) && is_aligned_bytes(dst, 4);
    if (packed4) {
        transpose_quantize_bf16_to_fp8_kernel<Fp8T, true>
            <<<grid, block, 0, ctx.stream>>>(src, dst, R, C, amax_slot, scale_slot, fp8_max);
    } else {
        transpose_quantize_bf16_to_fp8_kernel<Fp8T, false>
            <<<grid, block, 0, ctx.stream>>>(src, dst, R, C, amax_slot, scale_slot, fp8_max);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

const Mxfp8CachedWeight& get_or_cache_mxfp8_weight(CudaContext& ctx, const bf16* W, int N, int K) {
    auto it = ctx.mxfp8_weight_cache.find(W);
    if (it != ctx.mxfp8_weight_cache.end() && it->second.N == N && it->second.K == K) {
        return it->second;
    }
    if (it != ctx.mxfp8_weight_cache.end()) {
        if (it->second.w_fp8) cudaFreeAsync(it->second.w_fp8, ctx.stream);
        if (it->second.sf_w) cudaFreeAsync(it->second.sf_w, ctx.stream);
        ctx.mxfp8_weight_cache.erase(it);
        ++ctx.alloc_epoch;
    }
    size_t bytes_w = static_cast<size_t>(N) * K;
    size_t sf_w_bytes = mxfp8_sf_swizzle_bytes(N, K);
    Mxfp8CachedWeight cw{};
    cw.N = N;
    cw.K = K;
    try {
        UDIT_CUDA_CHECK(cudaMallocAsync(&cw.w_fp8, ((bytes_w + 255ULL) / 256ULL) * 256ULL,
                                        ctx.stream));
        UDIT_CUDA_CHECK(cudaMallocAsync(&cw.sf_w, ((sf_w_bytes + 255ULL) / 256ULL) * 256ULL,
                                        ctx.stream));
        launch_quantize_mxfp8_swizzled(ctx, W, reinterpret_cast<fp8_e4m3*>(cw.w_fp8), cw.sf_w, N,
                                       K);
    } catch (...) {
        if (cw.sf_w) cudaFreeAsync(cw.sf_w, ctx.stream);
        if (cw.w_fp8) cudaFreeAsync(cw.w_fp8, ctx.stream);
        throw;
    }
    ++ctx.alloc_epoch;
    return ctx.mxfp8_weight_cache.emplace(W, cw).first->second;
}

const Fp8CachedWeight& get_or_cache_fp8_weight(CudaContext& ctx, const bf16* W, int N, int K) {
    auto it = ctx.fp8_weight_cache.find(W);
    if (it != ctx.fp8_weight_cache.end() && it->second.N == N && it->second.K == K) {
        return it->second;
    }
    if (it != ctx.fp8_weight_cache.end()) {
        if (it->second.w_fp8) cudaFreeAsync(it->second.w_fp8, ctx.stream);
        if (it->second.scale_w) cudaFreeAsync(it->second.scale_w, ctx.stream);
        ctx.fp8_weight_cache.erase(it);
        ++ctx.alloc_epoch;
    }
    size_t bytes_w = static_cast<size_t>(N) * K;
    Fp8CachedWeight cw{};
    cw.N = N;
    cw.K = K;
    try {
        UDIT_CUDA_CHECK(cudaMallocAsync(&cw.w_fp8, ((bytes_w + 255ULL) / 256ULL) * 256ULL,
                                        ctx.stream));
        UDIT_CUDA_CHECK(cudaMallocAsync(&cw.scale_w, sizeof(float), ctx.stream));
        quantize_tensor_dynamic<fp8_e4m3>(ctx, W, reinterpret_cast<fp8_e4m3*>(cw.w_fp8), bytes_w,
                                          ctx.scalar_scales + 0, cw.scale_w, 448.0f);
    } catch (...) {
        if (cw.scale_w) cudaFreeAsync(cw.scale_w, ctx.stream);
        if (cw.w_fp8) cudaFreeAsync(cw.w_fp8, ctx.stream);
        throw;
    }
    ++ctx.alloc_epoch;
    return ctx.fp8_weight_cache.emplace(W, cw).first->second;
}

template <typename Fp8T>
void transpose_quantize_tensor_dynamic(CudaContext& ctx, const bf16* src, Fp8T* dst, int R, int C,
                                       float* amax_slot, float* scale_slot, float fp8_max) {
    size_t n = static_cast<size_t>(R) * C;
    compute_amax_bf16(ctx, src, n, amax_slot);
    transpose_quantize_from_amax<Fp8T>(ctx, src, dst, R, C, amax_slot, scale_slot, fp8_max);
}

// ----------------------------------------------------------------------------
// Native Blackwell sm_120f inline-PTX MXFP8 Tensor Core microkernel
// Uses mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X
// ----------------------------------------------------------------------------
__global__ void mxfp8_sm120f_ptx_gemm_kernel(const fp8_e4m3* __restrict__ A,
                                             const uint8_t* __restrict__ sfA,
                                             const fp8_e4m3* __restrict__ B,
                                             const uint8_t* __restrict__ sfB,
                                             float* __restrict__ D, int M, int N, int K) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)
    int tile_m = blockIdx.y * 16;
    int tile_n = blockIdx.x * 8;
    if (tile_m >= M || tile_n >= N) return;

    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;  // 0..7
    int tid_g = lane & 3;      // 0..3
    int k_blocks = K >> 5;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kb = 0; kb < k_blocks; ++kb) {
        int k0 = kb << 5;
        const uint8_t* a_row0 =
            reinterpret_cast<const uint8_t*>(A + static_cast<size_t>(tile_m + group_id) * K + k0);
        const uint8_t* a_row1 = reinterpret_cast<const uint8_t*>(
            A + static_cast<size_t>(tile_m + group_id + 8) * K + k0);
        const uint8_t* b_row =
            reinterpret_cast<const uint8_t*>(B + static_cast<size_t>(tile_n + group_id) * K + k0);

        uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_row0 + tid_g * 4);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(a_row1 + tid_g * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(a_row0 + tid_g * 4 + 16);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(a_row1 + tid_g * 4 + 16);

        uint32_t b0 = *reinterpret_cast<const uint32_t*>(b_row + tid_g * 4);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(b_row + tid_g * 4 + 16);

        uint8_t sa0 = sfA[static_cast<size_t>(tile_m + group_id) * k_blocks + kb];
        uint8_t sa1 = sfA[static_cast<size_t>(tile_m + group_id + 8) * k_blocks + kb];
        uint32_t sfa = static_cast<uint32_t>((tid_g & 1) ? sa1 : sa0);

        uint8_t sb0 = sfB[static_cast<size_t>(tile_n + group_id) * k_blocks + kb];
        uint32_t sfb = static_cast<uint32_t>(sb0);

        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }

    D[static_cast<size_t>(tile_m + group_id) * N + (tile_n + tid_g * 2)] = d0;
    D[static_cast<size_t>(tile_m + group_id) * N + (tile_n + tid_g * 2 + 1)] = d1;
    D[static_cast<size_t>(tile_m + group_id + 8) * N + (tile_n + tid_g * 2)] = d2;
    D[static_cast<size_t>(tile_m + group_id + 8) * N + (tile_n + tid_g * 2 + 1)] = d3;
#else
    (void)A;
    (void)sfA;
    (void)B;
    (void)sfB;
    (void)D;
    (void)M;
    (void)N;
    (void)K;
#endif
}

}  // namespace

void gemm_bf16_raw(CudaContext& ctx, bool transA, bool transB, int M, int N, int K, float alpha,
                   const bf16* A, int lda, const bf16* B, int ldb, float beta, bf16* C, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cublasOperation_t op_lt_A = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_lt_B = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublaslt_bf16_matmul(ctx, op_lt_A, op_lt_B, N, M, K, alpha, B, ldb, A, lda, beta, C, ldc);
}

void gemm_bf16_strided_batched(CudaContext& ctx, bool transA, bool transB, int M, int N, int K,
                               float alpha, const bf16* A, int lda, long long strideA,
                               const bf16* B, int ldb, long long strideB, float beta,
                               const bf16* C, int ldc, long long strideC, bf16* D, int ldd,
                               long long strideD, int batch_count) {
    if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return;
    cublasOperation_t op_lt_A = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_lt_B = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublaslt_bf16_matmul_ex(ctx, op_lt_A, op_lt_B, N, M, K, alpha, B, ldb, strideB, A, lda,
                            strideA, beta, C, ldc, strideC, D, ldd, strideD, batch_count);
}

bool gemm_mxfp8_tn_raw(CudaContext& ctx, const bf16* A, const bf16* B, const bf16* C_opt, bf16* D,
                       int M, int N, int K, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    if (!ctx.is_blackwell_sm120() || (M % 128 != 0) || (N % 128 != 0) || (K % 128 != 0)) {
        return false;
    }
    // Row-major D[M, N] = A[M, K] * B[N, K]^T + beta * C[M, N]
    // Col-major D_col[N, M] = B_col[K, N]^T * A_col[K, M] + beta * C_col[N, M]
    size_t bytes_b = static_cast<size_t>(N) * K;
    size_t bytes_a = static_cast<size_t>(M) * K;
    size_t sf_b = mxfp8_sf_swizzle_bytes(N, K);
    size_t sf_a = mxfp8_sf_swizzle_bytes(M, K);

    if (A == B && M == N) {
        ctx.ensure_fp8_scratch(bytes_a, 16, sf_a, 16);
        auto* a_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
        launch_quantize_mxfp8_swizzled(ctx, A, a_fp8, ctx.sf_buf_a, M, K);
        return cublaslt_mxfp8_tn_matmul_ex(ctx, N, M, K, a_fp8, K, a_fp8, K, ctx.sf_buf_a,
                                           ctx.sf_buf_a, C_opt, D, N, beta);
    }

    ctx.ensure_fp8_scratch(bytes_b, bytes_a, sf_b, sf_a);
    auto* b_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
    auto* a_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_b);
    launch_quantize_mxfp8_swizzled(ctx, B, b_fp8, ctx.sf_buf_a, N, K);
    launch_quantize_mxfp8_swizzled(ctx, A, a_fp8, ctx.sf_buf_b, M, K);
    return cublaslt_mxfp8_tn_matmul_ex(ctx, N, M, K, b_fp8, K, a_fp8, K, ctx.sf_buf_a, ctx.sf_buf_b,
                                       C_opt, D, N, beta);
}

bool gemm_mxfp8_sym_left_raw(CudaContext& ctx, const bf16* B_sym, const bf16* X, bf16* D, int M,
                             int N, float beta) {
    if (M <= 0 || N <= 0) return true;
    if (!ctx.is_blackwell_sm120() || (M % 128 != 0) || (N % 128 != 0)) {
        return false;
    }
    // Row-major D[M, N] = B_sym[M, M] * X[M, N] + beta * X[M, N]
    // Col-major D_col[N, M] = (X_t_col[M, N])^T * B_sym_col[M, M] + beta * X_col[N, M]
    // where X_t is row-major [N, M] (transpose of X[M, N]) and B_sym == B_sym^T.
    size_t bytes_xt = static_cast<size_t>(N) * M;
    size_t bytes_b = static_cast<size_t>(M) * M;
    size_t sf_xt = mxfp8_sf_swizzle_bytes(N, M);
    size_t sf_b = mxfp8_sf_swizzle_bytes(M, M);
    ctx.ensure_fp8_scratch(bytes_xt, bytes_b, sf_xt, sf_b);

    auto* xt_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
    auto* b_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_b);

    dim3 grid(static_cast<unsigned>(N / 32), static_cast<unsigned>(M / 32));
    transpose_quantize_mxfp8_swizzled_kernel<<<grid, 256, 0, ctx.stream>>>(X, xt_fp8, ctx.sf_buf_a,
                                                                           M, N);
    UDIT_CUDA_CHECK(cudaGetLastError());
    launch_quantize_mxfp8_swizzled(ctx, B_sym, b_fp8, ctx.sf_buf_b, M, M);

    return cublaslt_mxfp8_tn_matmul_ex(ctx, N, M, M, xt_fp8, M, b_fp8, M, ctx.sf_buf_a,
                                       ctx.sf_buf_b, X, D, N, beta);
}

void gemm_linear_fwd(CudaContext& ctx, const bf16* X, const bf16* W, const bf16* bias_opt,
                     bf16* Y, int M, int N, int K, PrecisionMode mode, int weight_cache_override) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_cache =
        (weight_cache_override >= 0) ? (weight_cache_override != 0) : ctx.enable_weight_cache;
    bool done = false;
    bool bias_applied = false;

    // 1. Try Blackwell sm_120f MXFP8 VEC32_UE8M0 when aligned to 128x4 scale tiles
    if (mode == PrecisionMode::MXFP8_SM120F && ctx.is_blackwell_sm120() && (M % 128 == 0) &&
        (N % 128 == 0) && (K % 128 == 0)) {
        size_t bytes_w = static_cast<size_t>(N) * K;
        size_t bytes_x = static_cast<size_t>(M) * K;
        size_t sf_w_bytes = mxfp8_sf_swizzle_bytes(N, K);
        size_t sf_x_bytes = mxfp8_sf_swizzle_bytes(M, K);

        const fp8_e4m3* w_fp8 = nullptr;
        const uint8_t* sf_w = nullptr;

        if (use_cache) {
            const auto& cw = get_or_cache_mxfp8_weight(ctx, W, N, K);
            w_fp8 = reinterpret_cast<const fp8_e4m3*>(cw.w_fp8);
            sf_w = cw.sf_w;
            ctx.ensure_fp8_scratch(16, bytes_x, 16, sf_x_bytes);
        } else {
            ctx.ensure_fp8_scratch(bytes_w, bytes_x, sf_w_bytes, sf_x_bytes);
            auto* w_tmp = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
            launch_quantize_mxfp8_swizzled(ctx, W, w_tmp, ctx.sf_buf_a, N, K);
            w_fp8 = w_tmp;
            sf_w = ctx.sf_buf_a;
        }

        auto* x_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_b);
        launch_quantize_mxfp8_swizzled(ctx, X, x_fp8, ctx.sf_buf_b, M, K);

        done = cublaslt_mxfp8_tn_matmul_ex(ctx, N, M, K, w_fp8, K, x_fp8, K, sf_w, ctx.sf_buf_b,
                                           nullptr, Y, N, 0.0f, bias_opt, &bias_applied);
    }

    // 2. Dynamic per-tensor FP8 (E4M3 x E4M3 -> BF16 with FP32 accum) when aligned to 16
    if (!done && (mode == PrecisionMode::FP8_DYNAMIC || mode == PrecisionMode::MXFP8_SM120F) &&
        (M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0)) {
        size_t bytes_w = static_cast<size_t>(N) * K;
        size_t bytes_x = static_cast<size_t>(M) * K;

        const fp8_e4m3* w_fp8 = nullptr;
        const float* scale_w = nullptr;

        if (use_cache) {
            const auto& cw = get_or_cache_fp8_weight(ctx, W, N, K);
            w_fp8 = reinterpret_cast<const fp8_e4m3*>(cw.w_fp8);
            scale_w = cw.scale_w;
            ctx.ensure_fp8_scratch(16, bytes_x);
        } else {
            ctx.ensure_fp8_scratch(bytes_w, bytes_x);
            auto* w_tmp = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
            quantize_tensor_dynamic<fp8_e4m3>(ctx, W, w_tmp, bytes_w, ctx.scalar_scales + 0,
                                              ctx.scalar_scales + 1, 448.0f);
            w_fp8 = w_tmp;
            scale_w = ctx.scalar_scales + 1;
        }

        auto* x_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_b);
        int cur_slot = ctx.fp8_amax_toggle;
        int nxt_slot = cur_slot ^ 1;
        ctx.fp8_amax_toggle = nxt_slot;
        float* amax_x = ctx.scalar_scales + 96 + cur_slot;
        float* next_amax = ctx.scalar_scales + 96 + nxt_slot;
        float* scale_x = ctx.scalar_scales + 98 + cur_slot;
        quantize_tensor_dynamic<fp8_e4m3>(ctx, X, x_fp8, bytes_x, amax_x, scale_x, 448.0f,
                                          /*zero_first=*/false, /*next_amax_zero=*/next_amax);

        done = cublaslt_fp8_tn_matmul(ctx, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, N, M, K, w_fp8, K,
                                      x_fp8, K, scale_w, scale_x, Y, N, false, bias_opt,
                                      &bias_applied);
    }

    // 3. Base BF16 Tensor Cores (FP32 accumulation)
    if (!done) {
        cublaslt_bf16_matmul(ctx, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, 1.0f, W, K, X, K, 0.0f, Y, N,
                             bias_opt, &bias_applied);
    }

    if (bias_opt != nullptr && !bias_applied) {
        launch_add_bias_row_major(ctx, Y, bias_opt, M, N);
    }
}

void gemm_linear_fwd_mxfp8_prequant(CudaContext& ctx, const fp8_e4m3* X_fp8, const uint8_t* sf_X,
                                    const bf16* W, const bf16* bias_opt, bf16* Y, int M, int N,
                                    int K, int weight_cache_override) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_cache =
        (weight_cache_override >= 0) ? (weight_cache_override != 0) : ctx.enable_weight_cache;
    size_t bytes_w = static_cast<size_t>(N) * K;
    size_t sf_w_bytes = mxfp8_sf_swizzle_bytes(N, K);

    const fp8_e4m3* w_fp8 = nullptr;
    const uint8_t* sf_w = nullptr;

    if (use_cache) {
        const auto& cw = get_or_cache_mxfp8_weight(ctx, W, N, K);
        w_fp8 = reinterpret_cast<const fp8_e4m3*>(cw.w_fp8);
        sf_w = cw.sf_w;
    } else {
        ctx.ensure_fp8_scratch(bytes_w, 16, sf_w_bytes, 16);
        auto* w_tmp = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
        launch_quantize_mxfp8_swizzled(ctx, W, w_tmp, ctx.sf_buf_a, N, K);
        w_fp8 = w_tmp;
        sf_w = ctx.sf_buf_a;
    }

    bool bias_applied = false;
    bool done = cublaslt_mxfp8_tn_matmul_ex(ctx, N, M, K, w_fp8, K, X_fp8, K, sf_w, sf_X, nullptr,
                                            Y, N, 0.0f, bias_opt, &bias_applied);
    if (!done) {
        throw std::runtime_error("gemm_linear_fwd_mxfp8_prequant: cuBLASLt MXFP8 GEMM failed");
    }
    if (bias_opt != nullptr && !bias_applied) {
        launch_add_bias_row_major(ctx, Y, bias_opt, M, N);
    }
}

void gemm_linear_fwd_fp8_with_amax(CudaContext& ctx, const bf16* X, const float* amax_x_slot,
                                   float* next_amax_zero_opt, const bf16* W, const bf16* bias_opt,
                                   bf16* Y, int M, int N, int K, int weight_cache_override) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_cache =
        (weight_cache_override >= 0) ? (weight_cache_override != 0) : ctx.enable_weight_cache;
    size_t bytes_w = static_cast<size_t>(N) * K;
    size_t bytes_x = static_cast<size_t>(M) * K;

    const fp8_e4m3* w_fp8 = nullptr;
    const float* scale_w = nullptr;

    if (use_cache) {
        const auto& cw = get_or_cache_fp8_weight(ctx, W, N, K);
        w_fp8 = reinterpret_cast<const fp8_e4m3*>(cw.w_fp8);
        scale_w = cw.scale_w;
        ctx.ensure_fp8_scratch(16, bytes_x);
    } else {
        ctx.ensure_fp8_scratch(bytes_w, bytes_x);
        auto* w_tmp = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
        quantize_tensor_dynamic<fp8_e4m3>(ctx, W, w_tmp, bytes_w, ctx.scalar_scales + 0,
                                          ctx.scalar_scales + 1, 448.0f);
        w_fp8 = w_tmp;
        scale_w = ctx.scalar_scales + 1;
    }

    auto* x_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_b);
    float* scale_x = ctx.scalar_scales + 98;
    quantize_tensor_from_amax<fp8_e4m3>(ctx, X, x_fp8, bytes_x, amax_x_slot, scale_x, 448.0f,
                                        next_amax_zero_opt);

    bool bias_applied = false;
    bool done = cublaslt_fp8_tn_matmul(ctx, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, N, M, K, w_fp8, K,
                                       x_fp8, K, scale_w, scale_x, Y, N, false, bias_opt,
                                       &bias_applied);
    if (!done) {
        cublaslt_bf16_matmul(ctx, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, 1.0f, W, K, X, K, 0.0f, Y, N,
                             bias_opt, &bias_applied);
    }
    if (bias_opt != nullptr && !bias_applied) {
        launch_add_bias_row_major(ctx, Y, bias_opt, M, N);
    }
}

void gemm_linear_bwd(CudaContext& ctx, const bf16* dY, const bf16* X, const bf16* W, bf16* dX,
                     bf16* dW, bf16* dbias_opt, int M, int N, int K, PrecisionMode mode,
                     bool accumulate_dW, bool accumulate_dX) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_fp8 = (mode == PrecisionMode::FP8_DYNAMIC || mode == PrecisionMode::MXFP8_SM120F);
    bool aligned_fp8 = use_fp8 && (M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0);
    bool dy_amax_ready = false;

    // 1. dX[M, K] = dY[M, N] * W[N, K]
    if (dX != nullptr) {
        bool done_dx = false;
        if (aligned_fp8) {
            size_t bytes_wt = static_cast<size_t>(K) * N;
            size_t bytes_dy = static_cast<size_t>(M) * N;
            ctx.ensure_fp8_scratch(bytes_wt, bytes_dy);

            auto* wt_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
            auto* dy_fp8 = reinterpret_cast<fp8_e5m2*>(ctx.fp8_buf_b);
            transpose_quantize_tensor_dynamic<fp8_e4m3>(ctx, W, wt_fp8, N, K, ctx.scalar_scales + 0,
                                                        ctx.scalar_scales + 1, 448.0f);
            quantize_tensor_dynamic<fp8_e5m2>(ctx, dY, dy_fp8, bytes_dy, ctx.scalar_scales + 2,
                                              ctx.scalar_scales + 3, 57344.0f);
            dy_amax_ready = true;
            done_dx = cublaslt_fp8_tn_matmul(ctx, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2, K, M, N, wt_fp8,
                                             N, dy_fp8, N, ctx.scalar_scales + 1,
                                             ctx.scalar_scales + 3, dX, K, accumulate_dX);
        }
        if (!done_dx) {
            cublaslt_bf16_matmul(ctx, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, 1.0f, W, K, dY, N,
                                 accumulate_dX ? 1.0f : 0.0f, dX, K);
        }
    }

    // 2. dW[N, K] (+)= dY[M, N]^T * X[M, K] (reuses dY amax & scale computed for dX!)
    if (dW != nullptr) {
        bool done_dw = false;
        if (aligned_fp8) {
            size_t bytes_xt = static_cast<size_t>(K) * M;
            size_t bytes_dyt = static_cast<size_t>(N) * M;
            ctx.ensure_fp8_scratch(bytes_xt, bytes_dyt);

            auto* xt_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
            auto* dyt_fp8 = reinterpret_cast<fp8_e5m2*>(ctx.fp8_buf_b);
            transpose_quantize_tensor_dynamic<fp8_e4m3>(ctx, X, xt_fp8, M, K, ctx.scalar_scales + 0,
                                                        ctx.scalar_scales + 1, 448.0f);
            if (!dy_amax_ready) {
                compute_amax_bf16(ctx, dY, bytes_dyt, ctx.scalar_scales + 2);
                transpose_quantize_from_amax<fp8_e5m2>(ctx, dY, dyt_fp8, M, N,
                                                       ctx.scalar_scales + 2, ctx.scalar_scales + 3,
                                                       57344.0f);
            } else {
                transpose_quantize_from_amax<fp8_e5m2>(ctx, dY, dyt_fp8, M, N,
                                                       ctx.scalar_scales + 2, nullptr, 57344.0f);
            }
            done_dw = cublaslt_fp8_tn_matmul(ctx, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2, K, N, M, xt_fp8,
                                             M, dyt_fp8, M, ctx.scalar_scales + 1,
                                             ctx.scalar_scales + 3, dW, K, accumulate_dW);
        }
        if (!done_dw) {
            cublaslt_bf16_matmul(ctx, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, 1.0f, X, K, dY, N,
                                 accumulate_dW ? 1.0f : 0.0f, dW, K);
        }
    }

    // 3. dbias[N] (+)= sum_m dY[m, n]
    if (dbias_opt != nullptr) {
        launch_reduce_dbias(ctx, dY, dbias_opt, M, N, accumulate_dW);
    }
}

void mxfp8_sm120f_ptx_gemm_f32(CudaContext& ctx, const bf16* A_bf16, const bf16* B_bf16,
                               float* D_f32, int M, int N, int K) {
    if (M == 0 || N == 0 || K == 0) return;
    if (M < 0 || N < 0 || K < 0 || (M % 16 != 0) || (N % 8 != 0) || (K % 32 != 0)) {
        throw std::invalid_argument(
            "mxfp8_sm120f_ptx_gemm_f32 requires non-negative M%16==0, N%8==0, K%32==0");
    }
    size_t bytes_a = static_cast<size_t>(M) * K;
    size_t bytes_b = static_cast<size_t>(N) * K;
    size_t sf_a = static_cast<size_t>(M) * (K >> 5);
    size_t sf_b = static_cast<size_t>(N) * (K >> 5);
    ctx.ensure_fp8_scratch(bytes_a, bytes_b, sf_a, sf_b);

    auto* a_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_a);
    auto* b_fp8 = reinterpret_cast<fp8_e4m3*>(ctx.fp8_buf_b);
    int warps_per_blk = 8;
    int blk_a = static_cast<int>(ceil_div(sf_a, warps_per_blk));
    int blk_b = static_cast<int>(ceil_div(sf_b, warps_per_blk));
    quantize_mxfp8_linear_kernel<<<blk_a, warps_per_blk * 32, 0, ctx.stream>>>(A_bf16, a_fp8,
                                                                               ctx.sf_buf_a, M, K);
    quantize_mxfp8_linear_kernel<<<blk_b, warps_per_blk * 32, 0, ctx.stream>>>(B_bf16, b_fp8,
                                                                               ctx.sf_buf_b, N, K);

    dim3 grid(static_cast<unsigned>(N / 8), static_cast<unsigned>(M / 16));
    mxfp8_sm120f_ptx_gemm_kernel<<<grid, 32, 0, ctx.stream>>>(a_fp8, ctx.sf_buf_a, b_fp8,
                                                              ctx.sf_buf_b, D_f32, M, N, K);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace udit
