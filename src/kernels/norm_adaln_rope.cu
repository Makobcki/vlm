/**
 * @file norm_adaln_rope.cu
 * @brief Fused CUDA 13.4 kernels for RMSNorm, AdaLN-Single modulation, gated residuals,
 *        U-Skip visual injection, QK-RMSNorm + 3D-mRoPE (16, 24, 24) / 1D-RoPE with
 *        NTK/YaRN resolution scaling, SwiGLU, SiLU, GELU, and empty-prompt-safe Masked AttnPool.
 */

#include "udit_kernels.cuh"

#include <algorithm>
#include <cmath>

namespace udit {

namespace {

struct alignas(16) Bf16x8 {
    __nv_bfloat162 v[4];
};

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool is_aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_int(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

/**
 * @brief Single-barrier block sum reduction broadcast to all threads in the CTA.
 *        Caller supplies s_warp[BLOCK_DIM / 32] (ping-ponged across loop iterations if reused).
 */
template <int BLOCK_DIM>
__device__ __forceinline__ float block_reduce_sum_smem(float v, float* s_warp) {
    constexpr int NUM_WARPS = BLOCK_DIM / 32;
    static_assert(BLOCK_DIM >= 32 && (BLOCK_DIM % 32) == 0 && (NUM_WARPS & (NUM_WARPS - 1)) == 0 &&
                      NUM_WARPS <= 32,
                  "BLOCK_DIM must be a power-of-2 multiple of 32");
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if constexpr (NUM_WARPS == 1) {
        return __shfl_sync(0xffffffff, v, 0);
    } else {
        if (lane == 0) s_warp[wid] = v;
        __syncthreads();
        float total = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = NUM_WARPS >> 1; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, off);
        }
        return __shfl_sync(0xffffffff, total, 0);
    }
}

template <int BLOCK_DIM>
__device__ __forceinline__ float block_reduce_max_smem(float v, float* s_warp) {
    constexpr int NUM_WARPS = BLOCK_DIM / 32;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if constexpr (NUM_WARPS == 1) {
        return __shfl_sync(0xffffffff, v, 0);
    } else {
        if (lane == 0) s_warp[wid] = v;
        __syncthreads();
        float best = (lane < NUM_WARPS) ? s_warp[lane] : -1e30f;
#pragma unroll
        for (int off = NUM_WARPS >> 1; off > 0; off >>= 1) {
            best = fmaxf(best, __shfl_down_sync(0xffffffff, best, off));
        }
        return __shfl_sync(0xffffffff, best, 0);
    }
}

template <int BLOCK_DIM>
__device__ __forceinline__ int block_reduce_sum_int_smem(int v, int* s_warp) {
    constexpr int NUM_WARPS = BLOCK_DIM / 32;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum_int(v);
    if constexpr (NUM_WARPS == 1) {
        return __shfl_sync(0xffffffff, v, 0);
    } else {
        if (lane == 0) s_warp[wid] = v;
        __syncthreads();
        int total = (lane < NUM_WARPS) ? s_warp[lane] : 0;
#pragma unroll
        for (int off = NUM_WARPS >> 1; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, off);
        }
        return __shfl_sync(0xffffffff, total, 0);
    }
}

__device__ __forceinline__ void atomic_max_abs_f32_norm(float* addr, float val) {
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

__device__ __forceinline__ float fast_tanhf(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_rcpf(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint2 pack_mxfp8_8_fast(const float vals[8], float inv_scale) {
    __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(vals[0] * inv_scale, vals[1] * inv_scale), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(vals[2] * inv_scale, vals[3] * inv_scale), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(vals[4] * inv_scale, vals[5] * inv_scale), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(vals[6] * inv_scale, vals[7] * inv_scale), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                      static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

__device__ __forceinline__ void quantize_store_mxfp8_8(const float vals[8], bool valid,
                                                       fp8_e4m3* q_dst, uint8_t* sf_dst, int row,
                                                       int kb, int sub_lane, int num_tile_cols) {
    float amax = 0.0f;
    if (valid) {
        float m01 =
            fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        float m23 =
            fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7])));
        amax = fmaxf(m01, m23);
    }
    // All 32 warp lanes participate unconditionally to avoid warp-sync divergence when D%256 != 0
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    if (valid) {
        uint8_t e = encode_ue8m0_from_amax(amax);
        float inv_scale = decode_ue8m0_inv(e);
        *reinterpret_cast<uint2*>(q_dst) = pack_mxfp8_8_fast(vals, inv_scale);
        if (sub_lane == 0) {
            sf_dst[mxfp8_sf_swizzle_offset(row, kb, num_tile_cols)] = e;
        }
    }
}

// ----------------------------------------------------------------------------
// Basic elementwise helpers (128-bit vectorized + scalar fallback)
// ----------------------------------------------------------------------------
__global__ void add_bf16_vec_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b,
                                    bf16* __restrict__ out, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        Bf16x8 va = reinterpret_cast<const Bf16x8*>(a)[idx];
        Bf16x8 vb = reinterpret_cast<const Bf16x8*>(b)[idx];
        Bf16x8 vo;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __bfloat1622float2(va.v[k]);
            float2 fb = __bfloat1622float2(vb.v[k]);
            vo.v[k] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        reinterpret_cast<Bf16x8*>(out)[idx] = vo;
    } else if (idx == vec_n) {
        for (size_t i = vec_n << 3; i < n; ++i) {
            out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
        }
    }
}

__global__ void add_bf16_scalar_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b,
                                       bf16* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

__global__ void add_inplace_bf16_vec_kernel(bf16* __restrict__ dst, const bf16* __restrict__ src,
                                            size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        Bf16x8 vd = reinterpret_cast<const Bf16x8*>(dst)[idx];
        Bf16x8 vs = reinterpret_cast<const Bf16x8*>(src)[idx];
        Bf16x8 vo;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fd = __bfloat1622float2(vd.v[k]);
            float2 fs = __bfloat1622float2(vs.v[k]);
            vo.v[k] = __floats2bfloat162_rn(fd.x + fs.x, fd.y + fs.y);
        }
        reinterpret_cast<Bf16x8*>(dst)[idx] = vo;
    } else if (idx == vec_n) {
        for (size_t i = vec_n << 3; i < n; ++i) {
            dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    }
}

__global__ void add_inplace_bf16_scalar_kernel(bf16* __restrict__ dst, const bf16* __restrict__ src,
                                               size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void add_f32_to_bf16_kernel(bf16* __restrict__ dst, const float* __restrict__ src,
                                       size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + src[i]);
    }
}

// ----------------------------------------------------------------------------
// Sinusoidal Timestep Embedding (dim = 256, scaled t * 1000)
// ----------------------------------------------------------------------------
__global__ void sinusoidal_timestep_kernel(const float* __restrict__ t, bf16* __restrict__ out,
                                           int B, int dim, float* __restrict__ zero_two_slots) {
    int b = blockIdx.x;
    int half = dim >> 1;
    if (b >= B || half <= 0) return;
    if (zero_two_slots != nullptr && b == 0 && threadIdx.x == 0) {
        zero_two_slots[0] = 0.0f;
        zero_two_slots[1] = 0.0f;
    }

    float t_scaled = t[b] * 1000.0f;
    float neg_log_10000_over_half = -logf(10000.0f) / static_cast<float>(half);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = expf(neg_log_10000_over_half * static_cast<float>(i));
        float angle = t_scaled * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        out[static_cast<size_t>(b) * dim + i] = __float2bfloat16(c);
        out[static_cast<size_t>(b) * dim + half + i] = __float2bfloat16(s);
    }
}

// ----------------------------------------------------------------------------
// RMSNorm (fwd + bwd)
// ----------------------------------------------------------------------------
template <int BLOCK_DIM>
__global__ void rmsnorm_fwd_vec_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                       bf16* __restrict__ y, float* __restrict__ rstd, int rows,
                                       int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int D8 = D >> 3;
    int c = threadIdx.x;
    const Bf16x8* xr = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * D);
    const Bf16x8* wr = reinterpret_cast<const Bf16x8*>(w);
    Bf16x8* yr = reinterpret_cast<Bf16x8*>(y + static_cast<size_t>(row) * D);

    float rx[8];
    float ss = 0.0f;
    if (c < D8) {
        Bf16x8 vx = xr[c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(vx.v[k]);
            rx[2 * k] = f.x;
            rx[2 * k + 1] = f.y;
            ss += f.x * f.x + f.y * f.y;
        }
    }

    __shared__ float s_warp[BLOCK_DIM / 32];
    float total_ss = block_reduce_sum_smem<BLOCK_DIM>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    if (c < D8) {
        Bf16x8 vw = wr[c];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            vy.v[k] = __floats2bfloat162_rn(rx[2 * k] * inv_rms * fw.x,
                                            rx[2 * k + 1] * inv_rms * fw.y);
        }
        yr[c] = vy;
    }
}

__global__ void rmsnorm_fwd_general_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                           bf16* __restrict__ y, float* __restrict__ rstd, int rows,
                                           int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const bf16* xr = x + static_cast<size_t>(row) * D;
    bf16* yr = y + static_cast<size_t>(row) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    __shared__ float s_warp[8];
    float total_ss = block_reduce_sum_smem<256>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16(v);
    }
}

template <int BLOCK_DIM>
__global__ void rmsnorm_bwd_vec_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                       const bf16* __restrict__ w, const float* __restrict__ rstd,
                                       bf16* __restrict__ dx, float* __restrict__ dw_f32, int rows,
                                       int D) {
    int D8 = D >> 3;
    int c = threadIdx.x;
    float rw[8];
    float acc_dw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (c < D8) {
        Bf16x8 vw = reinterpret_cast<const Bf16x8*>(w)[c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            rw[2 * k] = fw.x;
            rw[2 * k + 1] = fw.y;
        }
    }

    __shared__ float s_warp[2][BLOCK_DIM / 32];
    int iter = 0;
    float inv_D = 1.0f / static_cast<float>(D);

    for (int row = blockIdx.x; row < rows; row += gridDim.x, ++iter) {
        const Bf16x8* dyr = reinterpret_cast<const Bf16x8*>(dy + static_cast<size_t>(row) * D);
        const Bf16x8* xr = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * D);
        Bf16x8* dxr = reinterpret_cast<Bf16x8*>(dx + static_cast<size_t>(row) * D);
        float inv_rms = rstd[row];

        float rdy[8];
        float rx_hat[8];
        float dot = 0.0f;
        if (c < D8) {
            Bf16x8 vdy = dyr[c];
            Bf16x8 vx = xr[c];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fdy = __bfloat1622float2(vdy.v[k]);
                float2 fx = __bfloat1622float2(vx.v[k]);
                float xh0 = fx.x * inv_rms;
                float xh1 = fx.y * inv_rms;
                rdy[2 * k] = fdy.x;
                rdy[2 * k + 1] = fdy.y;
                rx_hat[2 * k] = xh0;
                rx_hat[2 * k + 1] = xh1;
                dot += fdy.x * rw[2 * k] * xh0 + fdy.y * rw[2 * k + 1] * xh1;
                acc_dw[2 * k] += fdy.x * xh0;
                acc_dw[2 * k + 1] += fdy.y * xh1;
            }
        }

        float total_dot = block_reduce_sum_smem<BLOCK_DIM>(dot, s_warp[iter & 1]);
        float coeff = total_dot * inv_D;

        if (c < D8) {
            Bf16x8 vdx;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float dx0 = inv_rms * (rdy[2 * k] * rw[2 * k] - rx_hat[2 * k] * coeff);
                float dx1 = inv_rms * (rdy[2 * k + 1] * rw[2 * k + 1] - rx_hat[2 * k + 1] * coeff);
                vdx.v[k] = __floats2bfloat162_rn(dx0, dx1);
            }
            dxr[c] = vdx;
        }
    }

    if (c < D8) {
        int base_d = c << 3;
        if (gridDim.x == 1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_f32[base_d + k] = acc_dw[k];
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) atomicAdd(&dw_f32[base_d + k], acc_dw[k]);
        }
    }
}

__global__ void rmsnorm_bwd_general_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                           const bf16* __restrict__ w,
                                           const float* __restrict__ rstd, bf16* __restrict__ dx,
                                           float* __restrict__ dw_f32, int rows, int D) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const bf16* dyr = dy + static_cast<size_t>(row) * D;
    const bf16* xr = x + static_cast<size_t>(row) * D;
    bf16* dxr = dx + static_cast<size_t>(row) * D;
    float inv_rms = rstd[row];

    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float x_norm = __bfloat162float(xr[d]) * inv_rms;
        float dyv = __bfloat162float(dyr[d]);
        float wv = __bfloat162float(w[d]);
        dot += dyv * wv * x_norm;
        atomicAdd(&dw_f32[d], dyv * x_norm);
    }
    __shared__ float s_warp[8];
    float total_dot = block_reduce_sum_smem<256>(dot, s_warp);
    float coeff = total_dot / static_cast<float>(D);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float x_norm = __bfloat162float(xr[d]) * inv_rms;
        float dyv = __bfloat162float(dyr[d]);
        float wv = __bfloat162float(w[d]);
        float dxv = inv_rms * (dyv * wv - x_norm * coeff);
        dxr[d] = __float2bfloat16(dxv);
    }
}

// ----------------------------------------------------------------------------
// Fused RMSNorm + AdaLN-Single (fwd + bwd) & Fused Gated Residual + RMSNorm + AdaLN
// ----------------------------------------------------------------------------
template <int BLOCK_DIM, bool TRACK_AMAX = false, bool OUT_MXFP8 = false>
__global__ void rmsnorm_adaln_fwd_vec_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                             const bf16* __restrict__ global_mod,
                                             const bf16* __restrict__ table_mod, int mod_stride,
                                             int g_slot, int b_slot, bf16* __restrict__ y,
                                             float* __restrict__ rstd, int B, int T, int D,
                                             float eps, float* __restrict__ amax_out = nullptr,
                                             fp8_e4m3* __restrict__ q_out = nullptr,
                                             uint8_t* __restrict__ sf_out = nullptr) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T || b >= B) return;
    int row = b * T + t;
    int D8 = D >> 3;
    int c = threadIdx.x;

    const Bf16x8* xr = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * D);

    float rx[8];
    float ss = 0.0f;
    if (c < D8) {
        Bf16x8 vx = xr[c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(vx.v[k]);
            rx[2 * k] = f.x;
            rx[2 * k + 1] = f.y;
            ss += f.x * f.x + f.y * f.y;
        }
    }

    __shared__ float s_warp[BLOCK_DIM / 32];
    float total_ss = block_reduce_sum_smem<BLOCK_DIM>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    float local_max = 0.0f;
    float ry[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (c < D8) {
        const Bf16x8* wr = reinterpret_cast<const Bf16x8*>(w);
        const Bf16x8* gg = reinterpret_cast<const Bf16x8*>(
            global_mod + (static_cast<size_t>(b) * mod_stride + g_slot) * D);
        const Bf16x8* gb = reinterpret_cast<const Bf16x8*>(
            global_mod + (static_cast<size_t>(b) * mod_stride + b_slot) * D);
        const Bf16x8* tg =
            reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(g_slot) * D);
        const Bf16x8* tb =
            reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(b_slot) * D);

        Bf16x8 vw = wr[c];
        Bf16x8 vgg = gg[c];
        Bf16x8 vgb = gb[c];
        Bf16x8 vtg = tg[c];
        Bf16x8 vtb = tb[c];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            float2 fgg = __bfloat1622float2(vgg.v[k]);
            float2 fgb = __bfloat1622float2(vgb.v[k]);
            float2 ftg = __bfloat1622float2(vtg.v[k]);
            float2 ftb = __bfloat1622float2(vtb.v[k]);
            float y0 = (rx[2 * k] * inv_rms * fw.x) * (1.0f + fgg.x + ftg.x) + (fgb.x + ftb.x);
            float y1 =
                (rx[2 * k + 1] * inv_rms * fw.y) * (1.0f + fgg.y + ftg.y) + (fgb.y + ftb.y);
            ry[2 * k] = y0;
            ry[2 * k + 1] = y1;
            if constexpr (!OUT_MXFP8) {
                vy.v[k] = __floats2bfloat162_rn(y0, y1);
            }
            if constexpr (TRACK_AMAX) {
                local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        if constexpr (!OUT_MXFP8) {
            reinterpret_cast<Bf16x8*>(y + static_cast<size_t>(row) * D)[c] = vy;
        }
    }
    if constexpr (OUT_MXFP8) {
        int k_blocks = D >> 5;
        int num_tile_cols = (k_blocks + 3) >> 2;
        quantize_store_mxfp8_8(ry, c < D8, q_out + static_cast<size_t>(row) * D + (c << 3), sf_out,
                               row, c >> 2, c & 3, num_tile_cols);
    }
    if constexpr (TRACK_AMAX) {
        __shared__ float s_amax[BLOCK_DIM / 32];
        float blk_max = block_reduce_max_smem<BLOCK_DIM>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) {
            atomic_max_abs_f32_norm(amax_out, blk_max);
        }
    }
}

template <int BLOCK_DIM, bool TRACK_AMAX = false, bool OUT_MXFP8 = false>
__global__ void uskip_rmsnorm_adaln_fwd_vec_kernel(
    const bf16* __restrict__ prev, const bf16* __restrict__ skip, const bf16* __restrict__ gate,
    const bf16* __restrict__ w, const bf16* __restrict__ global_mod,
    const bf16* __restrict__ table_mod, int mod_stride, int g_slot, int b_slot,
    bf16* __restrict__ x_out, bf16* __restrict__ y_out, float* __restrict__ rstd, int B, int L,
    int N_tot, int D, bool visual_only, float eps, float* __restrict__ amax_out = nullptr,
    fp8_e4m3* __restrict__ q_out = nullptr, uint8_t* __restrict__ sf_out = nullptr) {
    int n = blockIdx.x;
    int b = blockIdx.y;
    if (n >= N_tot || b >= B) return;
    int row = b * N_tot + n;
    int D8 = D >> 3;
    int c = threadIdx.x;

    float rx[8];
    float ss = 0.0f;
    if (c < D8) {
        size_t row_off = static_cast<size_t>(row) * D;
        Bf16x8 vp = reinterpret_cast<const Bf16x8*>(prev + row_off)[c];
        Bf16x8 vx;
        if (visual_only && n < L) {
            vx = vp;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(vx.v[k]);
                rx[2 * k] = f.x;
                rx[2 * k + 1] = f.y;
                ss += f.x * f.x + f.y * f.y;
            }
        } else {
            Bf16x8 vs = reinterpret_cast<const Bf16x8*>(skip + row_off)[c];
            Bf16x8 vg = reinterpret_cast<const Bf16x8*>(gate)[c];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fp = __bfloat1622float2(vp.v[k]);
                float2 fs = __bfloat1622float2(vs.v[k]);
                float2 fg = __bfloat1622float2(vg.v[k]);
                vx.v[k] = __floats2bfloat162_rn(fp.x + fg.x * fs.x, fp.y + fg.y * fs.y);
                float2 fx = __bfloat1622float2(vx.v[k]);
                rx[2 * k] = fx.x;
                rx[2 * k + 1] = fx.y;
                ss += fx.x * fx.x + fx.y * fx.y;
            }
        }
        if (x_out != nullptr) {
            reinterpret_cast<Bf16x8*>(x_out + row_off)[c] = vx;
        }
    }

    __shared__ float s_warp[BLOCK_DIM / 32];
    float total_ss = block_reduce_sum_smem<BLOCK_DIM>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    float local_max = 0.0f;
    float ry[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (c < D8) {
        const Bf16x8* wr = reinterpret_cast<const Bf16x8*>(w);
        const Bf16x8* gg = reinterpret_cast<const Bf16x8*>(
            global_mod + (static_cast<size_t>(b) * mod_stride + g_slot) * D);
        const Bf16x8* gb = reinterpret_cast<const Bf16x8*>(
            global_mod + (static_cast<size_t>(b) * mod_stride + b_slot) * D);
        const Bf16x8* tg =
            reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(g_slot) * D);
        const Bf16x8* tb =
            reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(b_slot) * D);

        Bf16x8 vw = wr[c];
        Bf16x8 vgg = gg[c];
        Bf16x8 vgb = gb[c];
        Bf16x8 vtg = tg[c];
        Bf16x8 vtb = tb[c];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            float2 fgg = __bfloat1622float2(vgg.v[k]);
            float2 fgb = __bfloat1622float2(vgb.v[k]);
            float2 ftg = __bfloat1622float2(vtg.v[k]);
            float2 ftb = __bfloat1622float2(vtb.v[k]);
            float y0 = (rx[2 * k] * inv_rms * fw.x) * (1.0f + fgg.x + ftg.x) + (fgb.x + ftb.x);
            float y1 =
                (rx[2 * k + 1] * inv_rms * fw.y) * (1.0f + fgg.y + ftg.y) + (fgb.y + ftb.y);
            ry[2 * k] = y0;
            ry[2 * k + 1] = y1;
            if constexpr (!OUT_MXFP8) {
                vy.v[k] = __floats2bfloat162_rn(y0, y1);
            }
            if constexpr (TRACK_AMAX) {
                local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        if constexpr (!OUT_MXFP8) {
            reinterpret_cast<Bf16x8*>(y_out + static_cast<size_t>(row) * D)[c] = vy;
        }
    }
    if constexpr (OUT_MXFP8) {
        int k_blocks = D >> 5;
        int num_tile_cols = (k_blocks + 3) >> 2;
        quantize_store_mxfp8_8(ry, c < D8, q_out + static_cast<size_t>(row) * D + (c << 3), sf_out,
                               row, c >> 2, c & 3, num_tile_cols);
    }
    if constexpr (TRACK_AMAX) {
        __shared__ float s_amax[BLOCK_DIM / 32];
        float blk_max = block_reduce_max_smem<BLOCK_DIM>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) {
            atomic_max_abs_f32_norm(amax_out, blk_max);
        }
    }
}

__global__ void rmsnorm_adaln_fwd_general_kernel(const bf16* __restrict__ x,
                                                 const bf16* __restrict__ w,
                                                 const bf16* __restrict__ global_mod,
                                                 const bf16* __restrict__ table_mod, int mod_stride,
                                                 int g_slot, int b_slot, bf16* __restrict__ y,
                                                 float* __restrict__ rstd, int B, int T, int D,
                                                 float eps, float* __restrict__ amax_out = nullptr) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T || b >= B) return;
    int row = b * T + t;

    const bf16* xr = x + static_cast<size_t>(row) * D;
    bf16* yr = y + static_cast<size_t>(row) * D;
    const bf16* gg = global_mod + (static_cast<size_t>(b) * mod_stride + g_slot) * D;
    const bf16* gb = global_mod + (static_cast<size_t>(b) * mod_stride + b_slot) * D;
    const bf16* tg = table_mod + static_cast<size_t>(g_slot) * D;
    const bf16* tb = table_mod + static_cast<size_t>(b_slot) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    __shared__ float s_warp[8];
    float total_ss = block_reduce_sum_smem<256>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    float local_max = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float x_norm = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        float gamma = 1.0f + __bfloat162float(gg[d]) + __bfloat162float(tg[d]);
        float beta = __bfloat162float(gb[d]) + __bfloat162float(tb[d]);
        float out_v = x_norm * gamma + beta;
        yr[d] = __float2bfloat16(out_v);
        if (amax_out != nullptr) local_max = fmaxf(local_max, fabsf(out_v));
    }
    if (amax_out != nullptr) {
        __shared__ float s_amax[8];
        float blk_max = block_reduce_max_smem<256>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) atomic_max_abs_f32_norm(amax_out, blk_max);
    }
}

template <int BLOCK_DIM, bool TRACK_AMAX = false, bool OUT_MXFP8 = false>
__global__ void gated_residual_rmsnorm_adaln_fwd_vec_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ h,
    const bf16* __restrict__ res_global_mod, const bf16* __restrict__ res_table_mod,
    int res_mod_stride, int a_slot, const bf16* __restrict__ norm_w,
    const bf16* __restrict__ norm_global_mod, const bf16* __restrict__ norm_table_mod,
    int norm_mod_stride, int g_slot, int b_slot, bf16* __restrict__ res_out,
    bf16* __restrict__ norm_out, float* __restrict__ rstd, int B, int T, int D, float eps,
    float* __restrict__ amax_out = nullptr, fp8_e4m3* __restrict__ q_out = nullptr,
    uint8_t* __restrict__ sf_out = nullptr) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T || b >= B) return;
    int row = b * T + t;
    int D8 = D >> 3;
    int c = threadIdx.x;

    float rr[8];
    float ss = 0.0f;
    if (c < D8) {
        const Bf16x8* xr = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * D);
        const Bf16x8* hr = reinterpret_cast<const Bf16x8*>(h + static_cast<size_t>(row) * D);
        const Bf16x8* rga = reinterpret_cast<const Bf16x8*>(
            res_global_mod + (static_cast<size_t>(b) * res_mod_stride + a_slot) * D);
        const Bf16x8* rta =
            reinterpret_cast<const Bf16x8*>(res_table_mod + static_cast<size_t>(a_slot) * D);

        Bf16x8 vx = xr[c];
        Bf16x8 vh = hr[c];
        Bf16x8 vga = rga[c];
        Bf16x8 vta = rta[c];
        Bf16x8 vres;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fx = __bfloat1622float2(vx.v[k]);
            float2 fh = __bfloat1622float2(vh.v[k]);
            float2 fga = __bfloat1622float2(vga.v[k]);
            float2 fta = __bfloat1622float2(vta.v[k]);
            float r0 = fx.x + (fga.x + fta.x) * fh.x;
            float r1 = fx.y + (fga.y + fta.y) * fh.y;
            vres.v[k] = __floats2bfloat162_rn(r0, r1);
            // Round-trip through BF16 in registers for bit-exact parity with unfused path & bwd
            float2 fr = __bfloat1622float2(vres.v[k]);
            rr[2 * k] = fr.x;
            rr[2 * k + 1] = fr.y;
            ss += fr.x * fr.x + fr.y * fr.y;
        }
        if (res_out != nullptr) {
            reinterpret_cast<Bf16x8*>(res_out + static_cast<size_t>(row) * D)[c] = vres;
        }
    }

    __shared__ float s_warp[BLOCK_DIM / 32];
    float total_ss = block_reduce_sum_smem<BLOCK_DIM>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    float local_max = 0.0f;
    float ry[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (c < D8) {
        const Bf16x8* wr = reinterpret_cast<const Bf16x8*>(norm_w);
        const Bf16x8* gg = reinterpret_cast<const Bf16x8*>(
            norm_global_mod + (static_cast<size_t>(b) * norm_mod_stride + g_slot) * D);
        const Bf16x8* gb = reinterpret_cast<const Bf16x8*>(
            norm_global_mod + (static_cast<size_t>(b) * norm_mod_stride + b_slot) * D);
        const Bf16x8* tg =
            reinterpret_cast<const Bf16x8*>(norm_table_mod + static_cast<size_t>(g_slot) * D);
        const Bf16x8* tb =
            reinterpret_cast<const Bf16x8*>(norm_table_mod + static_cast<size_t>(b_slot) * D);

        Bf16x8 vw = wr[c];
        Bf16x8 vgg = gg[c];
        Bf16x8 vgb = gb[c];
        Bf16x8 vtg = tg[c];
        Bf16x8 vtb = tb[c];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            float2 fgg = __bfloat1622float2(vgg.v[k]);
            float2 fgb = __bfloat1622float2(vgb.v[k]);
            float2 ftg = __bfloat1622float2(vtg.v[k]);
            float2 ftb = __bfloat1622float2(vtb.v[k]);
            float y0 = (rr[2 * k] * inv_rms * fw.x) * (1.0f + fgg.x + ftg.x) + (fgb.x + ftb.x);
            float y1 =
                (rr[2 * k + 1] * inv_rms * fw.y) * (1.0f + fgg.y + ftg.y) + (fgb.y + ftb.y);
            ry[2 * k] = y0;
            ry[2 * k + 1] = y1;
            if constexpr (!OUT_MXFP8) {
                vy.v[k] = __floats2bfloat162_rn(y0, y1);
            }
            if constexpr (TRACK_AMAX) {
                local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        if constexpr (!OUT_MXFP8) {
            reinterpret_cast<Bf16x8*>(norm_out + static_cast<size_t>(row) * D)[c] = vy;
        }
    }
    if constexpr (OUT_MXFP8) {
        int k_blocks = D >> 5;
        int num_tile_cols = (k_blocks + 3) >> 2;
        quantize_store_mxfp8_8(ry, c < D8, q_out + static_cast<size_t>(row) * D + (c << 3), sf_out,
                               row, c >> 2, c & 3, num_tile_cols);
    }
    if constexpr (TRACK_AMAX) {
        __shared__ float s_amax[BLOCK_DIM / 32];
        float blk_max = block_reduce_max_smem<BLOCK_DIM>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) {
            atomic_max_abs_f32_norm(amax_out, blk_max);
        }
    }
}

template <int BLOCK_DIM, bool TRACK_AMAX = false, bool OUT_MXFP8 = false>
__global__ void gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel(
    const bf16* __restrict__ res_x, const bf16* __restrict__ res_h,
    const bf16* __restrict__ res_global_mod, const bf16* __restrict__ res_table_mod,
    int res_mod_stride, int a_slot, const bf16* __restrict__ skip, const bf16* __restrict__ gate,
    const bf16* __restrict__ norm_w, const bf16* __restrict__ norm_global_mod,
    const bf16* __restrict__ norm_table_mod, int norm_mod_stride, int g_slot, int b_slot,
    bf16* __restrict__ x_out, bf16* __restrict__ y_out, float* __restrict__ rstd, int B, int L,
    int N_tot, int D, bool visual_only, float eps, float* __restrict__ amax_out = nullptr,
    fp8_e4m3* __restrict__ q_out = nullptr, uint8_t* __restrict__ sf_out = nullptr) {
    int n = blockIdx.x;
    int b = blockIdx.y;
    if (n >= N_tot || b >= B) return;
    int row = b * N_tot + n;
    int D8 = D >> 3;
    int c = threadIdx.x;

    float rx[8];
    float ss = 0.0f;
    if (c < D8) {
        size_t row_off = static_cast<size_t>(row) * D;
        Bf16x8 vx_in = reinterpret_cast<const Bf16x8*>(res_x + row_off)[c];
        Bf16x8 vh = reinterpret_cast<const Bf16x8*>(res_h + row_off)[c];
        Bf16x8 vga = reinterpret_cast<const Bf16x8*>(
            res_global_mod + (static_cast<size_t>(b) * res_mod_stride + a_slot) * D)[c];
        Bf16x8 vta =
            reinterpret_cast<const Bf16x8*>(res_table_mod + static_cast<size_t>(a_slot) * D)[c];
        Bf16x8 vprev;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fx = __bfloat1622float2(vx_in.v[k]);
            float2 fh = __bfloat1622float2(vh.v[k]);
            float2 fga = __bfloat1622float2(vga.v[k]);
            float2 fta = __bfloat1622float2(vta.v[k]);
            vprev.v[k] = __floats2bfloat162_rn(fx.x + (fga.x + fta.x) * fh.x,
                                               fx.y + (fga.y + fta.y) * fh.y);
        }

        Bf16x8 vx;
        if (visual_only && n < L) {
            vx = vprev;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(vx.v[k]);
                rx[2 * k] = f.x;
                rx[2 * k + 1] = f.y;
                ss += f.x * f.x + f.y * f.y;
            }
        } else {
            Bf16x8 vs = reinterpret_cast<const Bf16x8*>(skip + row_off)[c];
            Bf16x8 vg = reinterpret_cast<const Bf16x8*>(gate)[c];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fp = __bfloat1622float2(vprev.v[k]);
                float2 fs = __bfloat1622float2(vs.v[k]);
                float2 fg = __bfloat1622float2(vg.v[k]);
                vx.v[k] = __floats2bfloat162_rn(fp.x + fg.x * fs.x, fp.y + fg.y * fs.y);
                float2 fx = __bfloat1622float2(vx.v[k]);
                rx[2 * k] = fx.x;
                rx[2 * k + 1] = fx.y;
                ss += fx.x * fx.x + fx.y * fx.y;
            }
        }
        if (x_out != nullptr) {
            reinterpret_cast<Bf16x8*>(x_out + row_off)[c] = vx;
        }
    }

    __shared__ float s_warp[BLOCK_DIM / 32];
    float total_ss = block_reduce_sum_smem<BLOCK_DIM>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    float local_max = 0.0f;
    float ry[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (c < D8) {
        const Bf16x8* wr = reinterpret_cast<const Bf16x8*>(norm_w);
        const Bf16x8* gg = reinterpret_cast<const Bf16x8*>(
            norm_global_mod + (static_cast<size_t>(b) * norm_mod_stride + g_slot) * D);
        const Bf16x8* gb = reinterpret_cast<const Bf16x8*>(
            norm_global_mod + (static_cast<size_t>(b) * norm_mod_stride + b_slot) * D);
        const Bf16x8* tg =
            reinterpret_cast<const Bf16x8*>(norm_table_mod + static_cast<size_t>(g_slot) * D);
        const Bf16x8* tb =
            reinterpret_cast<const Bf16x8*>(norm_table_mod + static_cast<size_t>(b_slot) * D);

        Bf16x8 vw = wr[c];
        Bf16x8 vgg = gg[c];
        Bf16x8 vgb = gb[c];
        Bf16x8 vtg = tg[c];
        Bf16x8 vtb = tb[c];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            float2 fgg = __bfloat1622float2(vgg.v[k]);
            float2 fgb = __bfloat1622float2(vgb.v[k]);
            float2 ftg = __bfloat1622float2(vtg.v[k]);
            float2 ftb = __bfloat1622float2(vtb.v[k]);
            float y0 = (rx[2 * k] * inv_rms * fw.x) * (1.0f + fgg.x + ftg.x) + (fgb.x + ftb.x);
            float y1 =
                (rx[2 * k + 1] * inv_rms * fw.y) * (1.0f + fgg.y + ftg.y) + (fgb.y + ftb.y);
            ry[2 * k] = y0;
            ry[2 * k + 1] = y1;
            if constexpr (!OUT_MXFP8) {
                vy.v[k] = __floats2bfloat162_rn(y0, y1);
            }
            if constexpr (TRACK_AMAX) {
                local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        if constexpr (!OUT_MXFP8) {
            reinterpret_cast<Bf16x8*>(y_out + static_cast<size_t>(row) * D)[c] = vy;
        }
    }
    if constexpr (OUT_MXFP8) {
        int k_blocks = D >> 5;
        int num_tile_cols = (k_blocks + 3) >> 2;
        quantize_store_mxfp8_8(ry, c < D8, q_out + static_cast<size_t>(row) * D + (c << 3), sf_out,
                               row, c >> 2, c & 3, num_tile_cols);
    }
    if constexpr (TRACK_AMAX) {
        __shared__ float s_amax[BLOCK_DIM / 32];
        float blk_max = block_reduce_max_smem<BLOCK_DIM>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) {
            atomic_max_abs_f32_norm(amax_out, blk_max);
        }
    }
}

__global__ void gated_residual_rmsnorm_adaln_fwd_general_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ h,
    const bf16* __restrict__ res_global_mod, const bf16* __restrict__ res_table_mod,
    int res_mod_stride, int a_slot, const bf16* __restrict__ norm_w,
    const bf16* __restrict__ norm_global_mod, const bf16* __restrict__ norm_table_mod,
    int norm_mod_stride, int g_slot, int b_slot, bf16* __restrict__ res_out,
    bf16* __restrict__ norm_out, float* __restrict__ rstd, int B, int T, int D, float eps,
    float* __restrict__ amax_out = nullptr) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T || b >= B) return;
    int row = b * T + t;

    const bf16* xr = x + static_cast<size_t>(row) * D;
    const bf16* hr = h + static_cast<size_t>(row) * D;
    const bf16* rga = res_global_mod + (static_cast<size_t>(b) * res_mod_stride + a_slot) * D;
    const bf16* rta = res_table_mod + static_cast<size_t>(a_slot) * D;
    bf16* rr = (res_out != nullptr) ? (res_out + static_cast<size_t>(row) * D) : nullptr;
    bf16* yr = norm_out + static_cast<size_t>(row) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float alpha = __bfloat162float(rga[d]) + __bfloat162float(rta[d]);
        bf16 rv_bf16 = __float2bfloat16(__bfloat162float(xr[d]) + alpha * __bfloat162float(hr[d]));
        if (rr != nullptr) rr[d] = rv_bf16;
        float rv = __bfloat162float(rv_bf16);
        ss += rv * rv;
    }
    __shared__ float s_warp[8];
    float total_ss = block_reduce_sum_smem<256>(ss, s_warp);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;

    const bf16* gg = norm_global_mod + (static_cast<size_t>(b) * norm_mod_stride + g_slot) * D;
    const bf16* gb = norm_global_mod + (static_cast<size_t>(b) * norm_mod_stride + b_slot) * D;
    const bf16* tg = norm_table_mod + static_cast<size_t>(g_slot) * D;
    const bf16* tb = norm_table_mod + static_cast<size_t>(b_slot) * D;

    float local_max = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float rv;
        if (rr != nullptr) {
            rv = __bfloat162float(rr[d]);
        } else {
            float alpha = __bfloat162float(rga[d]) + __bfloat162float(rta[d]);
            rv = __bfloat162float(
                __float2bfloat16(__bfloat162float(xr[d]) + alpha * __bfloat162float(hr[d])));
        }
        float x_norm = rv * inv_rms * __bfloat162float(norm_w[d]);
        float gamma = 1.0f + __bfloat162float(gg[d]) + __bfloat162float(tg[d]);
        float beta = __bfloat162float(gb[d]) + __bfloat162float(tb[d]);
        float out_v = x_norm * gamma + beta;
        yr[d] = __float2bfloat16(out_v);
        if (amax_out != nullptr) local_max = fmaxf(local_max, fabsf(out_v));
    }
    if (amax_out != nullptr) {
        __shared__ float s_amax[8];
        float blk_max = block_reduce_max_smem<256>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) atomic_max_abs_f32_norm(amax_out, blk_max);
    }
}

template <int BLOCK_DIM>
__global__ void rmsnorm_adaln_bwd_vec_kernel(
    const bf16* __restrict__ dy, const bf16* __restrict__ x, const bf16* __restrict__ w,
    const bf16* __restrict__ global_mod, const bf16* __restrict__ table_mod,
    const float* __restrict__ rstd, int mod_stride, int g_slot, int b_slot, bf16* __restrict__ dx,
    float* __restrict__ dw_f32, float* __restrict__ dglobal_g_f32,
    float* __restrict__ dglobal_b_f32, int B, int T, int D) {
    int b = blockIdx.y;
    if (b >= B) return;
    int D8 = D >> 3;
    int c = threadIdx.x;

    float rw[8];
    float rgamma[8];
    float acc_dw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_dg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_db[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (c < D8) {
        const Bf16x8* wr = reinterpret_cast<const Bf16x8*>(w);
        const Bf16x8* gg = reinterpret_cast<const Bf16x8*>(
            global_mod + (static_cast<size_t>(b) * mod_stride + g_slot) * D);
        const Bf16x8* tg =
            reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(g_slot) * D);
        Bf16x8 vw = wr[c];
        Bf16x8 vgg = gg[c];
        Bf16x8 vtg = tg[c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(vw.v[k]);
            float2 fgg = __bfloat1622float2(vgg.v[k]);
            float2 ftg = __bfloat1622float2(vtg.v[k]);
            rw[2 * k] = fw.x;
            rw[2 * k + 1] = fw.y;
            rgamma[2 * k] = 1.0f + fgg.x + ftg.x;
            rgamma[2 * k + 1] = 1.0f + fgg.y + ftg.y;
        }
    }

    __shared__ float s_warp[2][BLOCK_DIM / 32];
    int iter = 0;
    float inv_D = 1.0f / static_cast<float>(D);

    for (int t = blockIdx.x; t < T; t += gridDim.x, ++iter) {
        int row = b * T + t;
        const Bf16x8* dyr = reinterpret_cast<const Bf16x8*>(dy + static_cast<size_t>(row) * D);
        const Bf16x8* xr = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * D);
        Bf16x8* dxr = reinterpret_cast<Bf16x8*>(dx + static_cast<size_t>(row) * D);
        float inv_rms = rstd[row];

        float rdxw[8];
        float rx_hat[8];
        float dot = 0.0f;
        if (c < D8) {
            Bf16x8 vdy = dyr[c];
            Bf16x8 vx = xr[c];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fdy = __bfloat1622float2(vdy.v[k]);
                float2 fx = __bfloat1622float2(vx.v[k]);
                float xh0 = fx.x * inv_rms;
                float xh1 = fx.y * inv_rms;
                float xw0 = xh0 * rw[2 * k];
                float xw1 = xh1 * rw[2 * k + 1];
                float d_xw0 = fdy.x * rgamma[2 * k];
                float d_xw1 = fdy.y * rgamma[2 * k + 1];

                rx_hat[2 * k] = xh0;
                rx_hat[2 * k + 1] = xh1;
                rdxw[2 * k] = d_xw0;
                rdxw[2 * k + 1] = d_xw1;

                dot += d_xw0 * xw0 + d_xw1 * xw1;
                acc_dw[2 * k] += d_xw0 * xh0;
                acc_dw[2 * k + 1] += d_xw1 * xh1;
                acc_dg[2 * k] += fdy.x * xw0;
                acc_dg[2 * k + 1] += fdy.y * xw1;
                acc_db[2 * k] += fdy.x;
                acc_db[2 * k + 1] += fdy.y;
            }
        }

        float total_dot = block_reduce_sum_smem<BLOCK_DIM>(dot, s_warp[iter & 1]);
        float coeff = total_dot * inv_D;

        if (c < D8) {
            Bf16x8 vdx;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float dx0 = inv_rms * (rdxw[2 * k] * rw[2 * k] - rx_hat[2 * k] * coeff);
                float dx1 = inv_rms * (rdxw[2 * k + 1] * rw[2 * k + 1] - rx_hat[2 * k + 1] * coeff);
                vdx.v[k] = __floats2bfloat162_rn(dx0, dx1);
            }
            dxr[c] = vdx;
        }
    }

    if (c < D8) {
        int base_d = c << 3;
        size_t b_off = static_cast<size_t>(b) * D + base_d;
        if (gridDim.x == 1 && B == 1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dw_f32[base_d + k] = acc_dw[k];
                dglobal_g_f32[b_off + k] = acc_dg[k];
                dglobal_b_f32[b_off + k] = acc_db[k];
            }
        } else if (gridDim.x == 1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                atomicAdd(&dw_f32[base_d + k], acc_dw[k]);
                dglobal_g_f32[b_off + k] = acc_dg[k];
                dglobal_b_f32[b_off + k] = acc_db[k];
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                atomicAdd(&dw_f32[base_d + k], acc_dw[k]);
                atomicAdd(&dglobal_g_f32[b_off + k], acc_dg[k]);
                atomicAdd(&dglobal_b_f32[b_off + k], acc_db[k]);
            }
        }
    }
}

__global__ void rmsnorm_adaln_bwd_general_kernel(
    const bf16* __restrict__ dy, const bf16* __restrict__ x, const bf16* __restrict__ w,
    const bf16* __restrict__ global_mod, const bf16* __restrict__ table_mod,
    const float* __restrict__ rstd, int mod_stride, int g_slot, int b_slot, bf16* __restrict__ dx,
    float* __restrict__ dw_f32, float* __restrict__ dglobal_g_f32,
    float* __restrict__ dglobal_b_f32, int B, int T, int D) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T || b >= B) return;
    int row = b * T + t;

    const bf16* dyr = dy + static_cast<size_t>(row) * D;
    const bf16* xr = x + static_cast<size_t>(row) * D;
    bf16* dxr = dx + static_cast<size_t>(row) * D;
    const bf16* gg = global_mod + (static_cast<size_t>(b) * mod_stride + g_slot) * D;
    const bf16* tg = table_mod + static_cast<size_t>(g_slot) * D;
    float inv_rms = rstd[row];

    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dyv = __bfloat162float(dyr[d]);
        float x_hat = __bfloat162float(xr[d]) * inv_rms;
        float wv = __bfloat162float(w[d]);
        float xw = x_hat * wv;
        float gamma = 1.0f + __bfloat162float(gg[d]) + __bfloat162float(tg[d]);
        float d_xw = dyv * gamma;
        dot += d_xw * xw;

        atomicAdd(&dw_f32[d], d_xw * x_hat);
        atomicAdd(&dglobal_g_f32[static_cast<size_t>(b) * D + d], dyv * xw);
        atomicAdd(&dglobal_b_f32[static_cast<size_t>(b) * D + d], dyv);
    }
    __shared__ float s_warp[8];
    float total_dot = block_reduce_sum_smem<256>(dot, s_warp);
    float coeff = total_dot / static_cast<float>(D);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dyv = __bfloat162float(dyr[d]);
        float x_hat = __bfloat162float(xr[d]) * inv_rms;
        float wv = __bfloat162float(w[d]);
        float gamma = 1.0f + __bfloat162float(gg[d]) + __bfloat162float(tg[d]);
        float dxv = inv_rms * (dyv * gamma * wv - x_hat * coeff);
        dxr[d] = __float2bfloat16(dxv);
    }
}

__global__ void rmsnorm_adaln_bwd_epilogue_kernel(
    bf16* __restrict__ dw, bf16* __restrict__ dglobal_mod, bf16* __restrict__ dtable_mod,
    const float* __restrict__ dw_f32, const float* __restrict__ dgg_f32,
    const float* __restrict__ dgb_f32, int B, int mod_stride, int g_slot, int b_slot, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    dw[d] = __float2bfloat16(__bfloat162float(dw[d]) + dw_f32[d]);

    float sum_g = 0.0f;
    float sum_b = 0.0f;
    for (int b = 0; b < B; ++b) {
        size_t s_idx = static_cast<size_t>(b) * D + d;
        float gv = dgg_f32[s_idx];
        float bv = dgb_f32[s_idx];
        sum_g += gv;
        sum_b += bv;

        bf16* dst_g = dglobal_mod + (static_cast<size_t>(b) * mod_stride + g_slot) * D + d;
        bf16* dst_b = dglobal_mod + (static_cast<size_t>(b) * mod_stride + b_slot) * D + d;
        *dst_g = __float2bfloat16(__bfloat162float(*dst_g) + gv);
        *dst_b = __float2bfloat16(__bfloat162float(*dst_b) + bv);
    }

    bf16* dtg = dtable_mod + static_cast<size_t>(g_slot) * D + d;
    bf16* dtb = dtable_mod + static_cast<size_t>(b_slot) * D + d;
    *dtg = __float2bfloat16(__bfloat162float(*dtg) + sum_g);
    *dtb = __float2bfloat16(__bfloat162float(*dtb) + sum_b);
}

// ----------------------------------------------------------------------------
// Gated residual & U-Skip visual injection (3D grids, uint4 vectorized, low-atomic bwd)
// ----------------------------------------------------------------------------
__global__ void gated_residual_fwd_vec_kernel(const bf16* __restrict__ x,
                                              const bf16* __restrict__ h,
                                              const bf16* __restrict__ global_mod,
                                              const bf16* __restrict__ table_mod, int mod_stride,
                                              int a_slot, bf16* __restrict__ out, int B, int T,
                                              int D) {
    int D8 = D >> 3;
    int t = blockIdx.x * blockDim.y + threadIdx.y;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (t >= T || c >= D8 || b >= B) return;

    size_t row_off = static_cast<size_t>(b * T + t) * D;
    const Bf16x8* xr = reinterpret_cast<const Bf16x8*>(x + row_off);
    const Bf16x8* hr = reinterpret_cast<const Bf16x8*>(h + row_off);
    Bf16x8* outr = reinterpret_cast<Bf16x8*>(out + row_off);
    const Bf16x8* ga = reinterpret_cast<const Bf16x8*>(
        global_mod + (static_cast<size_t>(b) * mod_stride + a_slot) * D);
    const Bf16x8* ta = reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(a_slot) * D);

    Bf16x8 vx = xr[c];
    Bf16x8 vh = hr[c];
    Bf16x8 vga = ga[c];
    Bf16x8 vta = ta[c];
    Bf16x8 vo;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fx = __bfloat1622float2(vx.v[k]);
        float2 fh = __bfloat1622float2(vh.v[k]);
        float2 fga = __bfloat1622float2(vga.v[k]);
        float2 fta = __bfloat1622float2(vta.v[k]);
        vo.v[k] = __floats2bfloat162_rn(fx.x + (fga.x + fta.x) * fh.x,
                                        fx.y + (fga.y + fta.y) * fh.y);
    }
    outr[c] = vo;
}

__global__ void gated_residual_fwd_scalar_kernel(const bf16* __restrict__ x,
                                                 const bf16* __restrict__ h,
                                                 const bf16* __restrict__ global_mod,
                                                 const bf16* __restrict__ table_mod, int mod_stride,
                                                 int a_slot, bf16* __restrict__ out, int B, int T,
                                                 int D) {
    int t = blockIdx.x * blockDim.y + threadIdx.y;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (t >= T || d >= D || b >= B) return;

    size_t idx = static_cast<size_t>(b * T + t) * D + d;
    float ga = __bfloat162float(global_mod[(static_cast<size_t>(b) * mod_stride + a_slot) * D + d]);
    float ta = __bfloat162float(table_mod[static_cast<size_t>(a_slot) * D + d]);
    out[idx] = __float2bfloat16(__bfloat162float(x[idx]) + (ga + ta) * __bfloat162float(h[idx]));
}

__global__ void gated_residual_bwd_vec_kernel(const bf16* __restrict__ dout,
                                              const bf16* __restrict__ h,
                                              const bf16* __restrict__ global_mod,
                                              const bf16* __restrict__ table_mod, int mod_stride,
                                              int a_slot, bf16* __restrict__ dx,
                                              bf16* __restrict__ dh,
                                              float* __restrict__ dglobal_a_f32, int B, int T,
                                              int D) {
    int D8 = D >> 3;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (c >= D8 || b >= B) return;

    const Bf16x8* ga = reinterpret_cast<const Bf16x8*>(
        global_mod + (static_cast<size_t>(b) * mod_stride + a_slot) * D);
    const Bf16x8* ta = reinterpret_cast<const Bf16x8*>(table_mod + static_cast<size_t>(a_slot) * D);
    Bf16x8 vga = ga[c];
    Bf16x8 vta = ta[c];
    float ralpha[8];
    float acc_da[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fga = __bfloat1622float2(vga.v[k]);
        float2 fta = __bfloat1622float2(vta.v[k]);
        ralpha[2 * k] = fga.x + fta.x;
        ralpha[2 * k + 1] = fga.y + fta.y;
    }

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        size_t row_off = static_cast<size_t>(b * T + t) * D;
        Bf16x8 vdo = reinterpret_cast<const Bf16x8*>(dout + row_off)[c];
        Bf16x8 vh = reinterpret_cast<const Bf16x8*>(h + row_off)[c];
        reinterpret_cast<Bf16x8*>(dx + row_off)[c] = vdo;

        Bf16x8 vdh;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fdo = __bfloat1622float2(vdo.v[k]);
            float2 fh = __bfloat1622float2(vh.v[k]);
            vdh.v[k] = __floats2bfloat162_rn(fdo.x * ralpha[2 * k], fdo.y * ralpha[2 * k + 1]);
            acc_da[2 * k] += fdo.x * fh.x;
            acc_da[2 * k + 1] += fdo.y * fh.y;
        }
        reinterpret_cast<Bf16x8*>(dh + row_off)[c] = vdh;
    }

    size_t b_off = static_cast<size_t>(b) * D + (static_cast<size_t>(c) << 3);
    if (gridDim.x == 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) dglobal_a_f32[b_off + k] = acc_da[k];
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&dglobal_a_f32[b_off + k], acc_da[k]);
    }
}

__global__ void gated_residual_bwd_scalar_kernel(const bf16* __restrict__ dout,
                                                 const bf16* __restrict__ h,
                                                 const bf16* __restrict__ global_mod,
                                                 const bf16* __restrict__ table_mod, int mod_stride,
                                                 int a_slot, bf16* __restrict__ dx,
                                                 bf16* __restrict__ dh,
                                                 float* __restrict__ dglobal_a_f32, int B, int T,
                                                 int D) {
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (d >= D || b >= B) return;

    float alpha =
        __bfloat162float(global_mod[(static_cast<size_t>(b) * mod_stride + a_slot) * D + d]) +
        __bfloat162float(table_mod[static_cast<size_t>(a_slot) * D + d]);
    float acc_da = 0.0f;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        size_t idx = static_cast<size_t>(b * T + t) * D + d;
        bf16 do_bf16 = dout[idx];
        float dov = __bfloat162float(do_bf16);
        float hv = __bfloat162float(h[idx]);
        dx[idx] = do_bf16;
        dh[idx] = __float2bfloat16(dov * alpha);
        acc_da += dov * hv;
    }
    size_t dst_idx = static_cast<size_t>(b) * D + d;
    if (gridDim.x == 1) {
        dglobal_a_f32[dst_idx] = acc_da;
    } else {
        atomicAdd(&dglobal_a_f32[dst_idx], acc_da);
    }
}

__global__ void gated_residual_bwd_epilogue_kernel(bf16* __restrict__ dglobal_mod,
                                                   bf16* __restrict__ dtable_mod,
                                                   const float* __restrict__ dga_f32, int B,
                                                   int mod_stride, int a_slot, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum_a = 0.0f;
    for (int b = 0; b < B; ++b) {
        float av = dga_f32[static_cast<size_t>(b) * D + d];
        sum_a += av;
        bf16* dst_g = dglobal_mod + (static_cast<size_t>(b) * mod_stride + a_slot) * D + d;
        *dst_g = __float2bfloat16(__bfloat162float(*dst_g) + av);
    }
    bf16* dta = dtable_mod + static_cast<size_t>(a_slot) * D + d;
    *dta = __float2bfloat16(__bfloat162float(*dta) + sum_a);
}

__global__ void uskip_add_fwd_vec_kernel(const bf16* __restrict__ prev,
                                         const bf16* __restrict__ skip,
                                         const bf16* __restrict__ gate, bf16* __restrict__ out,
                                         int B, int L, int N_tot, int D, bool visual_only) {
    int D8 = D >> 3;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (n >= N_tot || c >= D8 || b >= B) return;

    size_t row_off = static_cast<size_t>(b * N_tot + n) * D;
    Bf16x8 vp = reinterpret_cast<const Bf16x8*>(prev + row_off)[c];
    if (visual_only && n < L) {
        reinterpret_cast<Bf16x8*>(out + row_off)[c] = vp;
    } else {
        Bf16x8 vs = reinterpret_cast<const Bf16x8*>(skip + row_off)[c];
        Bf16x8 vg = reinterpret_cast<const Bf16x8*>(gate)[c];
        Bf16x8 vo;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fp = __bfloat1622float2(vp.v[k]);
            float2 fs = __bfloat1622float2(vs.v[k]);
            float2 fg = __bfloat1622float2(vg.v[k]);
            vo.v[k] = __floats2bfloat162_rn(fp.x + fg.x * fs.x, fp.y + fg.y * fs.y);
        }
        reinterpret_cast<Bf16x8*>(out + row_off)[c] = vo;
    }
}

__global__ void uskip_add_fwd_scalar_kernel(const bf16* __restrict__ prev,
                                            const bf16* __restrict__ skip,
                                            const bf16* __restrict__ gate, bf16* __restrict__ out,
                                            int B, int L, int N_tot, int D, bool visual_only) {
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (n >= N_tot || d >= D || b >= B) return;

    size_t idx = static_cast<size_t>(b * N_tot + n) * D + d;
    if (visual_only && n < L) {
        out[idx] = prev[idx];
    } else {
        float pv = __bfloat162float(prev[idx]);
        float sv = __bfloat162float(skip[idx]);
        float gv = __bfloat162float(gate[d]);
        out[idx] = __float2bfloat16(pv + gv * sv);
    }
}

__global__ void uskip_add_bwd_vec_kernel(const bf16* __restrict__ dout,
                                         const bf16* __restrict__ skip,
                                         const bf16* __restrict__ gate, bf16* __restrict__ dprev,
                                         bf16* __restrict__ dskip, float* __restrict__ dgate_f32,
                                         int B, int L, int N_tot, int D, bool visual_only) {
    int D8 = D >> 3;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (c >= D8 || b >= B) return;

    Bf16x8 vg = reinterpret_cast<const Bf16x8*>(gate)[c];
    float rg[8];
    float acc_dg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fg = __bfloat1622float2(vg.v[k]);
        rg[2 * k] = fg.x;
        rg[2 * k + 1] = fg.y;
    }

    for (int n = blockIdx.x; n < N_tot; n += gridDim.x) {
        size_t row_off = static_cast<size_t>(b * N_tot + n) * D;
        Bf16x8 vdo = reinterpret_cast<const Bf16x8*>(dout + row_off)[c];
        reinterpret_cast<Bf16x8*>(dprev + row_off)[c] = vdo;
        if (!visual_only || n >= L) {
            Bf16x8 vs = reinterpret_cast<const Bf16x8*>(skip + row_off)[c];
            Bf16x8 vds_prev = reinterpret_cast<const Bf16x8*>(dskip + row_off)[c];
            Bf16x8 vds;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fdo = __bfloat1622float2(vdo.v[k]);
                float2 fs = __bfloat1622float2(vs.v[k]);
                float2 fds = __bfloat1622float2(vds_prev.v[k]);
                vds.v[k] = __floats2bfloat162_rn(fds.x + fdo.x * rg[2 * k],
                                                 fds.y + fdo.y * rg[2 * k + 1]);
                acc_dg[2 * k] += fdo.x * fs.x;
                acc_dg[2 * k + 1] += fdo.y * fs.y;
            }
            reinterpret_cast<Bf16x8*>(dskip + row_off)[c] = vds;
        }
    }

    int base_d = c << 3;
    if (gridDim.x == 1 && B == 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) dgate_f32[base_d + k] = acc_dg[k];
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&dgate_f32[base_d + k], acc_dg[k]);
    }
}

__global__ void uskip_add_bwd_scalar_kernel(const bf16* __restrict__ dout,
                                            const bf16* __restrict__ skip,
                                            const bf16* __restrict__ gate, bf16* __restrict__ dprev,
                                            bf16* __restrict__ dskip, float* __restrict__ dgate_f32,
                                            int B, int L, int N_tot, int D, bool visual_only) {
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (d >= D || b >= B) return;

    float gv = __bfloat162float(gate[d]);
    float acc_dg = 0.0f;
    for (int n = blockIdx.x; n < N_tot; n += gridDim.x) {
        size_t idx = static_cast<size_t>(b * N_tot + n) * D + d;
        bf16 do_bf16 = dout[idx];
        dprev[idx] = do_bf16;
        if (!visual_only || n >= L) {
            float dov = __bfloat162float(do_bf16);
            float sv = __bfloat162float(skip[idx]);
            float prev_ds = __bfloat162float(dskip[idx]);
            dskip[idx] = __float2bfloat16(prev_ds + dov * gv);
            acc_dg += dov * sv;
        }
    }
    if (gridDim.x == 1 && B == 1) {
        dgate_f32[d] = acc_dg;
    } else {
        atomicAdd(&dgate_f32[d], acc_dg);
    }
}

// ----------------------------------------------------------------------------
// 3D-mRoPE (16, 24, 24) / 1D-RoPE (64) cache & Fused QK-RMSNorm + RoPE
// ----------------------------------------------------------------------------
__device__ inline float rope_inv_freq(int pair_idx, int axis_dim, float theta,
                                      RopeScalingMode mode, float scale, int base_grid) {
    float exp_val = -2.0f * static_cast<float>(pair_idx) / static_cast<float>(axis_dim);
    float base_omega = powf(theta, exp_val);
    if (scale <= 1.0f || mode == RopeScalingMode::NONE) {
        return base_omega;
    }
    if (mode == RopeScalingMode::NTK) {
        float theta_ntk =
            theta * powf(scale, static_cast<float>(axis_dim) / static_cast<float>(axis_dim - 2));
        return powf(theta_ntk, exp_val);
    }
    // YaRN ramp interpolation across frequency bands
    float low = 1.0f;
    float high = 32.0f;
    float wavelength = 2.0f * 3.14159265358979323846f / base_omega;
    float r = static_cast<float>(base_grid) / wavelength;  // cycles across base grid
    float ramp = fminf(fmaxf((r - low) / (high - low), 0.0f), 1.0f);
    return (1.0f - ramp) * (base_omega / scale) + ramp * base_omega;
}

__device__ inline void compute_rope_cos_sin(int pair_idx, int n, int L, int L_valid, int H_32,
                                            int W_32, RopeScalingMode rope_mode, int base_grid,
                                            float theta, bool is_1d_text_only, float& c_out,
                                            float& s_out, float& m_scale) {
    m_scale = 1.0f;
    if (is_1d_text_only) {
        float omega = powf(theta, -2.0f * static_cast<float>(pair_idx) / 64.0f);
        float angle = static_cast<float>(n) * omega;
        __sincosf(angle, &s_out, &c_out);
        return;
    }

    int G = (H_32 > W_32) ? H_32 : W_32;
    float scale = (G > base_grid) ? (static_cast<float>(G) / static_cast<float>(base_grid)) : 1.0f;
    if (rope_mode == RopeScalingMode::YARN && scale > 1.0f) {
        m_scale = 0.1f * logf(scale) + 1.0f;
    }

    // 3D-mRoPE split: 16 (pairs 0..7), 24 (pairs 8..19), 24 (pairs 20..31)
    if (pair_idx < 8) {
        // Axis 0: text position (p_txt = n for text, p_txt = L_valid for visual -> padding invariant)
        float pos = (n < L) ? static_cast<float>(n) : static_cast<float>(L_valid);
        float omega = rope_inv_freq(pair_idx, 16, theta, RopeScalingMode::NONE, 1.0f, base_grid);
        __sincosf(pos * omega, &s_out, &c_out);
        m_scale = 1.0f;  // YaRN scale applies only to spatial axes
    } else if (pair_idx < 20) {
        // Axis 1: centered y on H_32 x W_32 grid (0 for text)
        float y = 0.0f;
        if (n >= L) {
            int r = (n - L) / W_32;
            y = (static_cast<float>(r) + 0.5f) - 0.5f * static_cast<float>(H_32);
        }
        float omega = rope_inv_freq(pair_idx - 8, 24, theta, rope_mode, scale, base_grid);
        __sincosf(y * omega, &s_out, &c_out);
    } else {
        // Axis 2: centered x on H_32 x W_32 grid (0 for text)
        float x = 0.0f;
        if (n >= L) {
            int c = (n - L) % W_32;
            x = (static_cast<float>(c) + 0.5f) - 0.5f * static_cast<float>(W_32);
        }
        float omega = rope_inv_freq(pair_idx - 20, 24, theta, rope_mode, scale, base_grid);
        __sincosf(x * omega, &s_out, &c_out);
    }
}

__global__ void compute_l_valid_kernel(const uint8_t* __restrict__ text_mask,
                                       int* __restrict__ l_valid_out, int B, int L) {
    int b = blockIdx.x;
    if (b >= B) return;
    if (text_mask == nullptr) {
        if (threadIdx.x == 0) l_valid_out[b] = L;
        return;
    }
    const uint8_t* mrow = text_mask + static_cast<size_t>(b) * L;
    int cnt = 0;
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        cnt += (mrow[i] != 0) ? 1 : 0;
    }
    __shared__ int s_warp[8];
    int total = block_reduce_sum_int_smem<256>(cnt, s_warp);
    if (threadIdx.x == 0) l_valid_out[b] = total;
}

__global__ void fill_3d_mrope_cos_sin_kernel(const int* __restrict__ l_valid,
                                             float* __restrict__ cos_sin_out, int B, int L,
                                             int N_tot, int H_32, int W_32,
                                             RopeScalingMode rope_mode, int base_grid, float theta,
                                             bool is_1d_text_only) {
    // 4 warps/CTA (128 threads), each warp handles 1 (b, n) token across its 32 rotary pairs
    int warp_id = threadIdx.x >> 5;
    int pair = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    int b = blockIdx.y;
    if (b >= B || n >= N_tot) return;

    int L_valid = is_1d_text_only ? L : l_valid[b];
    float cs, sn, m_scale;
    compute_rope_cos_sin(pair, n, L, L_valid, H_32, W_32, rope_mode, base_grid, theta,
                         is_1d_text_only, cs, sn, m_scale);

    // Fold per-axis YaRN m_scale directly into (cos, sin) -> mathematically identical in fwd & bwd
    float2 out_pair = make_float2(cs * m_scale, sn * m_scale);
    reinterpret_cast<float2*>(cos_sin_out + static_cast<size_t>(b * N_tot + n) * 64)[pair] =
        out_pair;
}

__global__ void qk_rmsnorm_3d_mrope_fwd_kernel(const bf16* __restrict__ qkv,
                                               const bf16* __restrict__ q_norm_w,
                                               const bf16* __restrict__ k_norm_w,
                                               const float* __restrict__ cos_sin_cache,
                                               bf16* __restrict__ Q_out, bf16* __restrict__ K_out,
                                               bf16* __restrict__ V_out, float* __restrict__ q_rstd,
                                               float* __restrict__ k_rstd, int total_heads, int H) {
    // 4 warps/CTA (128 threads), each warp processes 1 (token, head) across 32 rotary pairs
    int warp_id = threadIdx.x >> 5;
    int pair = threadIdx.x & 31;
    int head_idx = blockIdx.x * 4 + warp_id;
    if (head_idx >= total_heads) return;

    int h = head_idx % H;
    int bn = head_idx / H;
    int D = H * 64;

    const bf16* row_qkv = qkv + static_cast<size_t>(bn) * (3 * D);
    const __nv_bfloat162* q_in2 = reinterpret_cast<const __nv_bfloat162*>(row_qkv + h * 64);
    const __nv_bfloat162* k_in2 = reinterpret_cast<const __nv_bfloat162*>(row_qkv + D + h * 64);
    const __nv_bfloat162* v_in2 = reinterpret_cast<const __nv_bfloat162*>(row_qkv + 2 * D + h * 64);

    float2 qf = __bfloat1622float2(q_in2[pair]);
    float2 kf = __bfloat1622float2(k_in2[pair]);
    __nv_bfloat162 v2 = v_in2[pair];

    float q_ss = qf.x * qf.x + qf.y * qf.y;
    float k_ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_ss += __shfl_xor_sync(0xffffffff, q_ss, off);
        k_ss += __shfl_xor_sync(0xffffffff, k_ss, off);
    }
    float qr = rsqrtf(q_ss * (1.0f / 64.0f) + 1e-6f);
    float kr = rsqrtf(k_ss * (1.0f / 64.0f) + 1e-6f);
    if (pair == 0) {
        if (q_rstd != nullptr) q_rstd[head_idx] = qr;
        if (k_rstd != nullptr) k_rstd[head_idx] = kr;
    }

    float2 qwf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_norm_w + h * 64)[pair]);
    float2 kwf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(k_norm_w + h * 64)[pair]);

    float qn0 = qf.x * qr * qwf.x;
    float qn1 = qf.y * qr * qwf.y;
    float kn0 = kf.x * kr * kwf.x;
    float kn1 = kf.y * kr * kwf.y;

    float2 cs = reinterpret_cast<const float2*>(cos_sin_cache + static_cast<size_t>(bn) * 64)[pair];

    float q_rot0 = qn0 * cs.x - qn1 * cs.y;
    float q_rot1 = qn0 * cs.y + qn1 * cs.x;
    float k_rot0 = kn0 * cs.x - kn1 * cs.y;
    float k_rot1 = kn0 * cs.y + kn1 * cs.x;

    size_t out_base = static_cast<size_t>(head_idx) * 64;
    reinterpret_cast<__nv_bfloat162*>(Q_out + out_base)[pair] =
        __floats2bfloat162_rn(q_rot0, q_rot1);
    reinterpret_cast<__nv_bfloat162*>(K_out + out_base)[pair] =
        __floats2bfloat162_rn(k_rot0, k_rot1);
    reinterpret_cast<__nv_bfloat162*>(V_out + out_base)[pair] = v2;
}

__global__ void qk_rmsnorm_3d_mrope_fp8_fwd_kernel(
    const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm_w,
    const bf16* __restrict__ k_norm_w, const float* __restrict__ cos_sin_cache,
    const uint8_t* __restrict__ text_mask, fp8_e4m3* __restrict__ Q_fp8,
    fp8_e4m3* __restrict__ K_fp8, fp8_e4m3* __restrict__ V_fp8_T, float* __restrict__ q_scales,
    float* __restrict__ k_scales, float* __restrict__ v_scales, int B, int N_tot, int L, int H,
    int num_tiles) {
    // 256 threads = 8 warps; each CTA owns one 64-token x 64-dim tile of (b, h)
    // Each warp handles 8 tokens; lane 0..31 handles rotary pair 0..31.
    int tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tile_start = tile * 64;
    int D = H * 64;

    int tid = threadIdx.x;  // 0..255
    int warp_id = tid >> 5;
    int pair = tid & 31;

    float2 qwf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_norm_w + h * 64)[pair]);
    float2 kwf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(k_norm_w + h * 64)[pair]);

    float q0_arr[8], q1_arr[8];
    float k0_arr[8], k1_arr[8];
    float v0_arr[8], v1_arr[8];

    float q_max = 0.0f;
    float k_max = 0.0f;
    float v_max = 0.0f;

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        int local_n = warp_id * 8 + step;
        int n = tile_start + local_n;
        bool valid = (n < N_tot);
        if (valid && n < L && text_mask != nullptr) {
            valid = (text_mask[static_cast<size_t>(b) * L + n] != 0);
        }
        if (valid) {
            int bn = b * N_tot + n;
            const bf16* row_qkv = qkv + static_cast<size_t>(bn) * (3 * D);
            float2 qf = __bfloat1622float2(
                reinterpret_cast<const __nv_bfloat162*>(row_qkv + h * 64)[pair]);
            float2 kf = __bfloat1622float2(
                reinterpret_cast<const __nv_bfloat162*>(row_qkv + D + h * 64)[pair]);
            float2 vf = __bfloat1622float2(
                reinterpret_cast<const __nv_bfloat162*>(row_qkv + 2 * D + h * 64)[pair]);

            float q_ss = qf.x * qf.x + qf.y * qf.y;
            float k_ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_ss += __shfl_xor_sync(0xffffffff, q_ss, off);
                k_ss += __shfl_xor_sync(0xffffffff, k_ss, off);
            }
            float qr = rsqrtf(q_ss * (1.0f / 64.0f) + 1e-6f);
            float kr = rsqrtf(k_ss * (1.0f / 64.0f) + 1e-6f);

            float qn0 = qf.x * qr * qwf.x;
            float qn1 = qf.y * qr * qwf.y;
            float kn0 = kf.x * kr * kwf.x;
            float kn1 = kf.y * kr * kwf.y;

            float2 cs =
                reinterpret_cast<const float2*>(cos_sin_cache + static_cast<size_t>(bn) * 64)[pair];
            float qr0 = qn0 * cs.x - qn1 * cs.y;
            float qr1 = qn0 * cs.y + qn1 * cs.x;
            float kr0 = kn0 * cs.x - kn1 * cs.y;
            float kr1 = kn0 * cs.y + kn1 * cs.x;

            q0_arr[step] = qr0;
            q1_arr[step] = qr1;
            k0_arr[step] = kr0;
            k1_arr[step] = kr1;
            v0_arr[step] = vf.x;
            v1_arr[step] = vf.y;

            q_max = fmaxf(q_max, fmaxf(fabsf(qr0), fabsf(qr1)));
            k_max = fmaxf(k_max, fmaxf(fabsf(kr0), fabsf(kr1)));
            v_max = fmaxf(v_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
        } else {
            q0_arr[step] = 0.0f;
            q1_arr[step] = 0.0f;
            k0_arr[step] = 0.0f;
            k1_arr[step] = 0.0f;
            v0_arr[step] = 0.0f;
            v1_arr[step] = 0.0f;
        }
    }

    // Tile-wide max reduction across all 8 warps (single sync)
    q_max = warp_reduce_max(q_max);
    k_max = warp_reduce_max(k_max);
    v_max = warp_reduce_max(v_max);

    __shared__ float s_qmax[8];
    __shared__ float s_kmax[8];
    __shared__ float s_vmax[8];
    if (pair == 0) {
        s_qmax[warp_id] = q_max;
        s_kmax[warp_id] = k_max;
        s_vmax[warp_id] = v_max;
    }
    __syncthreads();

    float tq = (pair < 8) ? s_qmax[pair] : 0.0f;
    float tk = (pair < 8) ? s_kmax[pair] : 0.0f;
    float tv = (pair < 8) ? s_vmax[pair] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tq = fmaxf(tq, __shfl_down_sync(0xffffffff, tq, off));
        tk = fmaxf(tk, __shfl_down_sync(0xffffffff, tk, off));
        tv = fmaxf(tv, __shfl_down_sync(0xffffffff, tv, off));
    }
    tq = __shfl_sync(0xffffffff, tq, 0);
    tk = __shfl_sync(0xffffffff, tk, 0);
    tv = __shfl_sync(0xffffffff, tv, 0);

    float qs = (tq > 1e-12f) ? fmaxf(tq * (1.0f / 448.0f), 1e-12f) : 1.0f;
    float ks = (tk > 1e-12f) ? fmaxf(tk * (1.0f / 448.0f), 1e-12f) : 1.0f;
    float vs = (tv > 1e-12f) ? fmaxf(tv * (1.0f / 448.0f), 1e-12f) : 1.0f;
    if (tid == 0) {
        size_t s_idx = static_cast<size_t>(bh) * num_tiles + tile;
        q_scales[s_idx] = qs;
        k_scales[s_idx] = ks;
        v_scales[s_idx] = vs;
    }

    float inv_q = 1.0f / qs;
    float inv_k = 1.0f / ks;
    float inv_v = 1.0f / vs;

    __shared__ uint8_t sV_tmp[64][68];
    size_t tile_base = (static_cast<size_t>(bh) * num_tiles + tile) * 64ULL * 64ULL;

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        int local_n = warp_id * 8 + step;
        size_t row_off = tile_base + static_cast<size_t>(local_n) * 64ULL;
        __nv_fp8x2_storage_t q2 =
            __nv_cvt_float2_to_fp8x2(make_float2(q0_arr[step] * inv_q, q1_arr[step] * inv_q),
                                     __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t k2 =
            __nv_cvt_float2_to_fp8x2(make_float2(k0_arr[step] * inv_k, k1_arr[step] * inv_k),
                                     __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t v2 =
            __nv_cvt_float2_to_fp8x2(make_float2(v0_arr[step] * inv_v, v1_arr[step] * inv_v),
                                     __NV_SATFINITE, __NV_E4M3);

        reinterpret_cast<uint16_t*>(Q_fp8 + row_off)[pair] = q2;
        reinterpret_cast<uint16_t*>(K_fp8 + row_off)[pair] = k2;
        reinterpret_cast<uint16_t*>(&sV_tmp[local_n][pair * 2])[0] = v2;
    }
    __syncthreads();

    // Transpose V_fp8 into [B*H, num_tiles, 64_d, 64_k_perm] via coalesced 128-bit uint4 stores
    int d = tid >> 2;          // 0..63
    int k_chunk16 = tid & 3;   // 0..3 -> 16 k_perm elements
    uint8_t buf[16];
    int k_base16 = k_chunk16 * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int pair4 = (j >> 2) & 3;
        int sub8 = (j >> 1) & 1;
        int bit = j & 1;
        int src_n = k_base16 + sub8 * 8 + pair4 * 2 + bit;
        buf[j] = sV_tmp[src_n][d];
    }
    uint4 v4;
    std::memcpy(&v4, buf, sizeof(v4));
    *reinterpret_cast<uint4*>(V_fp8_T + tile_base + static_cast<size_t>(d) * 64ULL + k_base16) = v4;
}

__global__ void qk_rmsnorm_3d_mrope_bwd_kernel(
    const bf16* __restrict__ dQ, const bf16* __restrict__ dK, const bf16* __restrict__ dV,
    const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm_w,
    const bf16* __restrict__ k_norm_w, const float* __restrict__ q_rstd,
    const float* __restrict__ k_rstd, const float* __restrict__ cos_sin_cache,
    bf16* __restrict__ dqkv, float* __restrict__ dqw_f32, float* __restrict__ dkw_f32, int BN,
    int H) {
    // 4 warps/CTA (128 threads); each warp owns one fixed head h and grid-strides over tokens bn
    int warp_id = threadIdx.x >> 5;
    int pair = threadIdx.x & 31;
    int h = blockIdx.y * 4 + warp_id;
    if (h >= H) return;

    int D = H * 64;
    float2 qwf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_norm_w + h * 64)[pair]);
    float2 kwf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(k_norm_w + h * 64)[pair]);

    float acc_dqw0 = 0.0f, acc_dqw1 = 0.0f;
    float acc_dkw0 = 0.0f, acc_dkw1 = 0.0f;

    for (int bn = blockIdx.x; bn < BN; bn += gridDim.x) {
        int head_idx = bn * H + h;
        float2 cs =
            reinterpret_cast<const float2*>(cos_sin_cache + static_cast<size_t>(bn) * 64)[pair];

        size_t out_base = static_cast<size_t>(head_idx) * 64;
        float2 dqf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(dQ + out_base)[pair]);
        float2 dkf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(dK + out_base)[pair]);
        __nv_bfloat162 dv2 = reinterpret_cast<const __nv_bfloat162*>(dV + out_base)[pair];

        // Inverse rotation (with YaRN m_scale already folded into cs.x, cs.y)
        float dqn0 = dqf.x * cs.x + dqf.y * cs.y;
        float dqn1 = -dqf.x * cs.y + dqf.y * cs.x;
        float dkn0 = dkf.x * cs.x + dkf.y * cs.y;
        float dkn1 = -dkf.x * cs.y + dkf.y * cs.x;

        const bf16* row_qkv = qkv + static_cast<size_t>(bn) * (3 * D);
        bf16* row_dqkv = dqkv + static_cast<size_t>(bn) * (3 * D);

        float qr = q_rstd[head_idx];
        float kr = k_rstd[head_idx];

        float2 qf =
            __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + h * 64)[pair]);
        float2 kf =
            __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + D + h * 64)[pair]);

        float qh0 = qf.x * qr, qh1 = qf.y * qr;
        float kh0 = kf.x * kr, kh1 = kf.y * kr;

        acc_dqw0 += dqn0 * qh0;
        acc_dqw1 += dqn1 * qh1;
        acc_dkw0 += dkn0 * kh0;
        acc_dkw1 += dkn1 * kh1;

        float q_dot = dqn0 * qwf.x * qh0 + dqn1 * qwf.y * qh1;
        float k_dot = dkn0 * kwf.x * kh0 + dkn1 * kwf.y * kh1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_dot += __shfl_xor_sync(0xffffffff, q_dot, off);
            k_dot += __shfl_xor_sync(0xffffffff, k_dot, off);
        }
        float q_coeff = q_dot * (1.0f / 64.0f);
        float k_coeff = k_dot * (1.0f / 64.0f);

        reinterpret_cast<__nv_bfloat162*>(row_dqkv + h * 64)[pair] =
            __floats2bfloat162_rn(qr * (dqn0 * qwf.x - qh0 * q_coeff),
                                  qr * (dqn1 * qwf.y - qh1 * q_coeff));
        reinterpret_cast<__nv_bfloat162*>(row_dqkv + D + h * 64)[pair] =
            __floats2bfloat162_rn(kr * (dkn0 * kwf.x - kh0 * k_coeff),
                                  kr * (dkn1 * kwf.y - kh1 * k_coeff));
        reinterpret_cast<__nv_bfloat162*>(row_dqkv + 2 * D + h * 64)[pair] = dv2;
    }

    int w_idx = h * 64 + 2 * pair;
    if (gridDim.x == 1) {
        dqw_f32[w_idx] = acc_dqw0;
        dqw_f32[w_idx + 1] = acc_dqw1;
        dkw_f32[w_idx] = acc_dkw0;
        dkw_f32[w_idx + 1] = acc_dkw1;
    } else {
        atomicAdd(&dqw_f32[w_idx], acc_dqw0);
        atomicAdd(&dqw_f32[w_idx + 1], acc_dqw1);
        atomicAdd(&dkw_f32[w_idx], acc_dkw0);
        atomicAdd(&dkw_f32[w_idx + 1], acc_dkw1);
    }
}

__global__ void qk_rmsnorm_bwd_epilogue_kernel(bf16* __restrict__ dq_norm_w,
                                               bf16* __restrict__ dk_norm_w,
                                               const float* __restrict__ dqw_f32,
                                               const float* __restrict__ dkw_f32, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    dq_norm_w[d] = __float2bfloat16(__bfloat162float(dq_norm_w[d]) + dqw_f32[d]);
    dk_norm_w[d] = __float2bfloat16(__bfloat162float(dk_norm_w[d]) + dkw_f32[d]);
}

// ----------------------------------------------------------------------------
// SwiGLU, SiLU, GELU (fwd + bwd, 2D grids + uint4 vectorization + __expf)
// ----------------------------------------------------------------------------
template <bool TRACK_AMAX = false>
__global__ void swiglu_fwd_vec_kernel(const bf16* __restrict__ gate_up, bf16* __restrict__ out,
                                      int rows, int d_ffn,
                                      float* __restrict__ amax_out = nullptr) {
    int d8 = d_ffn >> 3;
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    float local_max = 0.0f;
    if (r < rows && c < d8) {
        const bf16* row = gate_up + static_cast<size_t>(r) * (2 * d_ffn);
        Bf16x8 vu = reinterpret_cast<const Bf16x8*>(row)[c];
        Bf16x8 vv = reinterpret_cast<const Bf16x8*>(row + d_ffn)[c];
        Bf16x8 vo;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fu = __bfloat1622float2(vu.v[k]);
            float2 fv = __bfloat1622float2(vv.v[k]);
            float sig0 = fast_rcpf(1.0f + __expf(-fu.x));
            float sig1 = fast_rcpf(1.0f + __expf(-fu.y));
            float o0 = (fu.x * sig0) * fv.x;
            float o1 = (fu.y * sig1) * fv.y;
            vo.v[k] = __floats2bfloat162_rn(o0, o1);
            if constexpr (TRACK_AMAX) {
                local_max = fmaxf(local_max, fmaxf(fabsf(o0), fabsf(o1)));
            }
        }
        reinterpret_cast<Bf16x8*>(out + static_cast<size_t>(r) * d_ffn)[c] = vo;
    }
    if constexpr (TRACK_AMAX) {
        __shared__ float s_amax[8];
        int tid = threadIdx.y * blockDim.x + threadIdx.x;
        int lane = tid & 31;
        int wid = tid >> 5;
        int nwarps = (blockDim.x * blockDim.y) >> 5;
        local_max = warp_reduce_max(local_max);
        if (lane == 0) s_amax[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float best = (lane < nwarps) ? s_amax[lane] : 0.0f;
            best = warp_reduce_max(best);
            if (lane == 0 && best > 0.0f) atomic_max_abs_f32_norm(amax_out, best);
        }
    }
}

__global__ void swiglu_mxfp8_fwd_kernel(const bf16* __restrict__ gate_up,
                                        fp8_e4m3* __restrict__ q_out,
                                        uint8_t* __restrict__ sf_out, int rows, int d_ffn) {
    int k_blocks = d_ffn >> 5;
    int num_tile_cols = (k_blocks + 3) >> 2;
    int tx_global = blockIdx.x * blockDim.x + threadIdx.x;
    int kb = tx_global >> 2;
    int sub_lane = tx_global & 3;
    int k_off = (kb << 5) + (sub_lane << 3);
    bool k_valid = (kb < k_blocks);

    int by_i = static_cast<int>(blockDim.y);
    int r_limit = ((rows + by_i - 1) / by_i) * by_i;
    int r_stride = static_cast<int>(gridDim.y) * by_i;

    for (int r = blockIdx.y * by_i + static_cast<int>(threadIdx.y); r < r_limit; r += r_stride) {
        bool valid = k_valid && (r < rows);
        float vals[8];
        float amax = 0.0f;
        if (valid) {
            const bf16* row = gate_up + static_cast<size_t>(r) * (2 * d_ffn);
            Bf16x8 vu = *reinterpret_cast<const Bf16x8*>(row + k_off);
            Bf16x8 vv = *reinterpret_cast<const Bf16x8*>(row + d_ffn + k_off);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fu = __bfloat1622float2(vu.v[k]);
                float2 fv = __bfloat1622float2(vv.v[k]);
                float sig0 = fast_rcpf(1.0f + __expf(-fu.x));
                float sig1 = fast_rcpf(1.0f + __expf(-fu.y));
                float o0 = (fu.x * sig0) * fv.x;
                float o1 = (fu.y * sig1) * fv.y;
                vals[2 * k] = o0;
                vals[2 * k + 1] = o1;
                amax = fmaxf(amax, fmaxf(fabsf(o0), fabsf(o1)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        if (valid) {
            uint8_t e = encode_ue8m0_from_amax(amax);
            float inv_scale = decode_ue8m0_inv(e);
            *reinterpret_cast<uint2*>(q_out + static_cast<size_t>(r) * d_ffn + k_off) =
                pack_mxfp8_8_fast(vals, inv_scale);
            if (sub_lane == 0) {
                sf_out[mxfp8_sf_swizzle_offset(r, kb, num_tile_cols)] = e;
            }
        }
    }
}

__global__ void swiglu_fwd_scalar_kernel(const bf16* __restrict__ gate_up, bf16* __restrict__ out,
                                         int rows, int d_ffn,
                                         float* __restrict__ amax_out = nullptr) {
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    float local_max = 0.0f;
    if (r < rows && c < d_ffn) {
        const bf16* row = gate_up + static_cast<size_t>(r) * (2 * d_ffn);
        float u = __bfloat162float(row[c]);
        float v = __bfloat162float(row[d_ffn + c]);
        float sig = 1.0f / (1.0f + __expf(-u));
        float o = (u * sig) * v;
        out[static_cast<size_t>(r) * d_ffn + c] = __float2bfloat16(o);
        if (amax_out != nullptr) local_max = fabsf(o);
    }
    if (amax_out != nullptr) {
        __shared__ float s_amax[8];
        int tid = threadIdx.y * blockDim.x + threadIdx.x;
        int lane = tid & 31;
        int wid = tid >> 5;
        int nwarps = (blockDim.x * blockDim.y) >> 5;
        local_max = warp_reduce_max(local_max);
        if (lane == 0) s_amax[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float best = (lane < nwarps) ? s_amax[lane] : 0.0f;
            best = warp_reduce_max(best);
            if (lane == 0 && best > 0.0f) atomic_max_abs_f32_norm(amax_out, best);
        }
    }
}

__global__ void swiglu_bwd_vec_kernel(const bf16* __restrict__ dout,
                                      const bf16* __restrict__ gate_up,
                                      bf16* __restrict__ dgate_up, int rows, int d_ffn) {
    int d8 = d_ffn >> 3;
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= rows || c >= d8) return;

    const bf16* row = gate_up + static_cast<size_t>(r) * (2 * d_ffn);
    bf16* drow = dgate_up + static_cast<size_t>(r) * (2 * d_ffn);

    Bf16x8 vu = reinterpret_cast<const Bf16x8*>(row)[c];
    Bf16x8 vv = reinterpret_cast<const Bf16x8*>(row + d_ffn)[c];
    Bf16x8 vdy = reinterpret_cast<const Bf16x8*>(dout + static_cast<size_t>(r) * d_ffn)[c];
    Bf16x8 vdu, vdv;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fu = __bfloat1622float2(vu.v[k]);
        float2 fv = __bfloat1622float2(vv.v[k]);
        float2 fdy = __bfloat1622float2(vdy.v[k]);

        float sig0 = fast_rcpf(1.0f + __expf(-fu.x));
        float sig1 = fast_rcpf(1.0f + __expf(-fu.y));
        float silu0 = fu.x * sig0;
        float silu1 = fu.y * sig1;
        float dsilu0 = sig0 * (1.0f + fu.x * (1.0f - sig0));
        float dsilu1 = sig1 * (1.0f + fu.y * (1.0f - sig1));

        vdu.v[k] = __floats2bfloat162_rn(fdy.x * fv.x * dsilu0, fdy.y * fv.y * dsilu1);
        vdv.v[k] = __floats2bfloat162_rn(fdy.x * silu0, fdy.y * silu1);
    }
    reinterpret_cast<Bf16x8*>(drow)[c] = vdu;
    reinterpret_cast<Bf16x8*>(drow + d_ffn)[c] = vdv;
}

__global__ void swiglu_bwd_scalar_kernel(const bf16* __restrict__ dout,
                                         const bf16* __restrict__ gate_up,
                                         bf16* __restrict__ dgate_up, int rows, int d_ffn) {
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= rows || c >= d_ffn) return;

    const bf16* row = gate_up + static_cast<size_t>(r) * (2 * d_ffn);
    bf16* drow = dgate_up + static_cast<size_t>(r) * (2 * d_ffn);

    float u = __bfloat162float(row[c]);
    float v = __bfloat162float(row[d_ffn + c]);
    float dy = __bfloat162float(dout[static_cast<size_t>(r) * d_ffn + c]);
    float sig = 1.0f / (1.0f + __expf(-u));
    float silu_u = u * sig;
    float dsilu_du = sig * (1.0f + u * (1.0f - sig));

    drow[c] = __float2bfloat16(dy * v * dsilu_du);
    drow[d_ffn + c] = __float2bfloat16(dy * silu_u);
}

__global__ void silu_fwd_vec_kernel(const bf16* __restrict__ x, bf16* __restrict__ y, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        Bf16x8 vx = reinterpret_cast<const Bf16x8*>(x)[idx];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(vx.v[k]);
            vy.v[k] = __floats2bfloat162_rn(f.x / (1.0f + __expf(-f.x)),
                                            f.y / (1.0f + __expf(-f.y)));
        }
        reinterpret_cast<Bf16x8*>(y)[idx] = vy;
    } else if (idx == vec_n) {
        for (size_t i = vec_n << 3; i < n; ++i) {
            float v = __bfloat162float(x[i]);
            y[i] = __float2bfloat16(v / (1.0f + __expf(-v)));
        }
    }
}

__global__ void silu_fwd_scalar_kernel(const bf16* __restrict__ x, bf16* __restrict__ y, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        y[i] = __float2bfloat16(v / (1.0f + __expf(-v)));
    }
}

__global__ void silu_bwd_vec_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                    bf16* __restrict__ dx, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        Bf16x8 vdy = reinterpret_cast<const Bf16x8*>(dy)[idx];
        Bf16x8 vx = reinterpret_cast<const Bf16x8*>(x)[idx];
        Bf16x8 vdx;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fdy = __bfloat1622float2(vdy.v[k]);
            float2 fx = __bfloat1622float2(vx.v[k]);
            float s0 = 1.0f / (1.0f + __expf(-fx.x));
            float s1 = 1.0f / (1.0f + __expf(-fx.y));
            vdx.v[k] = __floats2bfloat162_rn(fdy.x * s0 * (1.0f + fx.x * (1.0f - s0)),
                                             fdy.y * s1 * (1.0f + fx.y * (1.0f - s1)));
        }
        reinterpret_cast<Bf16x8*>(dx)[idx] = vdx;
    } else if (idx == vec_n) {
        for (size_t i = vec_n << 3; i < n; ++i) {
            float v = __bfloat162float(x[i]);
            float sig = 1.0f / (1.0f + __expf(-v));
            dx[i] = __float2bfloat16(__bfloat162float(dy[i]) * sig * (1.0f + v * (1.0f - sig)));
        }
    }
}

__global__ void silu_bwd_scalar_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                       bf16* __restrict__ dx, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        float sig = 1.0f / (1.0f + __expf(-v));
        dx[i] = __float2bfloat16(__bfloat162float(dy[i]) * sig * (1.0f + v * (1.0f - sig)));
    }
}

__device__ __forceinline__ float gelu_fwd_elem(float v) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + fast_tanhf(inner));
}

__device__ __forceinline__ float gelu_bwd_elem(float dyv, float v) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    float t = fast_tanhf(inner);
    float dt = (1.0f - t * t) * kSqrt2OverPi * (1.0f + 3.0f * 0.044715f * v * v);
    float dgelu = 0.5f * (1.0f + t) + 0.5f * v * dt;
    return dyv * dgelu;
}

template <bool TRACK_AMAX = false>
__global__ void gelu_fwd_vec_kernel(const bf16* __restrict__ x, bf16* __restrict__ y, size_t n,
                                    float* __restrict__ amax_out = nullptr) {
    size_t vec_n = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float local_max = 0.0f;
    if (idx < vec_n) {
        Bf16x8 vx = reinterpret_cast<const Bf16x8*>(x)[idx];
        Bf16x8 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(vx.v[k]);
            float g0 = gelu_fwd_elem(f.x);
            float g1 = gelu_fwd_elem(f.y);
            vy.v[k] = __floats2bfloat162_rn(g0, g1);
            if constexpr (TRACK_AMAX) {
                local_max = fmaxf(local_max, fmaxf(fabsf(g0), fabsf(g1)));
            }
        }
        reinterpret_cast<Bf16x8*>(y)[idx] = vy;
    } else if (idx == vec_n) {
        for (size_t i = vec_n << 3; i < n; ++i) {
            float g = gelu_fwd_elem(__bfloat162float(x[i]));
            y[i] = __float2bfloat16(g);
            if constexpr (TRACK_AMAX) local_max = fmaxf(local_max, fabsf(g));
        }
    }
    if constexpr (TRACK_AMAX) {
        __shared__ float s_amax[8];
        float blk_max = block_reduce_max_smem<256>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) {
            atomic_max_abs_f32_norm(amax_out, blk_max);
        }
    }
}

__global__ void gelu_mxfp8_fwd_kernel(const bf16* __restrict__ x, fp8_e4m3* __restrict__ q_out,
                                      uint8_t* __restrict__ sf_out, int rows, int K) {
    int k_blocks = K >> 5;
    int num_tile_cols = (k_blocks + 3) >> 2;
    int tx_global = blockIdx.x * blockDim.x + threadIdx.x;
    int kb = tx_global >> 2;
    int sub_lane = tx_global & 3;
    int k_off = (kb << 5) + (sub_lane << 3);
    bool k_valid = (kb < k_blocks);

    int by_i = static_cast<int>(blockDim.y);
    int r_limit = ((rows + by_i - 1) / by_i) * by_i;
    int r_stride = static_cast<int>(gridDim.y) * by_i;

    for (int r = blockIdx.y * by_i + static_cast<int>(threadIdx.y); r < r_limit; r += r_stride) {
        bool valid = k_valid && (r < rows);
        float vals[8];
        float amax = 0.0f;
        size_t elem_off = static_cast<size_t>(r) * K + k_off;
        if (valid) {
            Bf16x8 vx = *reinterpret_cast<const Bf16x8*>(x + elem_off);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(vx.v[k]);
                float g0 = gelu_fwd_elem(f.x);
                float g1 = gelu_fwd_elem(f.y);
                vals[2 * k] = g0;
                vals[2 * k + 1] = g1;
                amax = fmaxf(amax, fmaxf(fabsf(g0), fabsf(g1)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        if (valid) {
            uint8_t e = encode_ue8m0_from_amax(amax);
            float inv_scale = decode_ue8m0_inv(e);
            *reinterpret_cast<uint2*>(q_out + elem_off) = pack_mxfp8_8_fast(vals, inv_scale);
            if (sub_lane == 0) {
                sf_out[mxfp8_sf_swizzle_offset(r, kb, num_tile_cols)] = e;
            }
        }
    }
}

__global__ void gelu_fwd_scalar_kernel(const bf16* __restrict__ x, bf16* __restrict__ y, size_t n,
                                       float* __restrict__ amax_out = nullptr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float local_max = 0.0f;
    if (i < n) {
        float g = gelu_fwd_elem(__bfloat162float(x[i]));
        y[i] = __float2bfloat16(g);
        if (amax_out != nullptr) local_max = fabsf(g);
    }
    if (amax_out != nullptr) {
        __shared__ float s_amax[8];
        float blk_max = block_reduce_max_smem<256>(local_max, s_amax);
        if (threadIdx.x == 0 && blk_max > 0.0f) atomic_max_abs_f32_norm(amax_out, blk_max);
    }
}

__global__ void gelu_bwd_vec_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                    bf16* __restrict__ dx, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        Bf16x8 vdy = reinterpret_cast<const Bf16x8*>(dy)[idx];
        Bf16x8 vx = reinterpret_cast<const Bf16x8*>(x)[idx];
        Bf16x8 vdx;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fdy = __bfloat1622float2(vdy.v[k]);
            float2 fx = __bfloat1622float2(vx.v[k]);
            vdx.v[k] =
                __floats2bfloat162_rn(gelu_bwd_elem(fdy.x, fx.x), gelu_bwd_elem(fdy.y, fx.y));
        }
        reinterpret_cast<Bf16x8*>(dx)[idx] = vdx;
    } else if (idx == vec_n) {
        for (size_t i = vec_n << 3; i < n; ++i) {
            dx[i] = __float2bfloat16(gelu_bwd_elem(__bfloat162float(dy[i]), __bfloat162float(x[i])));
        }
    }
}

__global__ void gelu_bwd_scalar_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                       bf16* __restrict__ dx, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dx[i] = __float2bfloat16(gelu_bwd_elem(__bfloat162float(dy[i]), __bfloat162float(x[i])));
    }
}

// ----------------------------------------------------------------------------
// Masked Multi-Head Attention Pooling (arbitrary L, parallel, empty-prompt safe)
// ----------------------------------------------------------------------------
template <int BLOCK_DIM>
__global__ void masked_attn_pool_fwd_kernel(const bf16* __restrict__ x_norm,
                                            const bf16* __restrict__ logits,
                                            const uint8_t* __restrict__ mask,
                                            bf16* __restrict__ pooled, float* __restrict__ weights,
                                            int B, int L, int H, int d_head) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= H || b >= B) return;

    int tid = threadIdx.x;
    int D = H * d_head;
    float* w_row = weights + (static_cast<size_t>(b) * H + h) * L;
    const uint8_t* m_row = (mask != nullptr) ? (mask + static_cast<size_t>(b) * L) : nullptr;

    // Pass 1: parallel max logit & valid token count over arbitrary L
    float local_max = -1e30f;
    int local_valid = 0;
    for (int l = tid; l < L; l += BLOCK_DIM) {
        bool m = (m_row == nullptr) || (m_row[l] != 0);
        if (m) {
            local_valid = 1;
            float lv = __bfloat162float(logits[(static_cast<size_t>(b) * L + l) * H + h]);
            local_max = fmaxf(local_max, lv);
        }
    }

    __shared__ int s_valid[BLOCK_DIM / 32];
    __shared__ float s_red[2][BLOCK_DIM / 32];
    int any_valid = block_reduce_sum_int_smem<BLOCK_DIM>(local_valid, s_valid);
    if (any_valid == 0) {
        for (int l = tid; l < L; l += BLOCK_DIM) w_row[l] = 0.0f;
        for (int d = tid; d < d_head; d += BLOCK_DIM) {
            pooled[static_cast<size_t>(b) * D + h * d_head + d] = __float2bfloat16(0.0f);
        }
        return;
    }

    float max_l = block_reduce_max_smem<BLOCK_DIM>(local_max, s_red[0]);

    // Pass 2: parallel exp(logit - max_l) and sum
    float local_sum = 0.0f;
    for (int l = tid; l < L; l += BLOCK_DIM) {
        bool m = (m_row == nullptr) || (m_row[l] != 0);
        float e =
            m ? __expf(__bfloat162float(logits[(static_cast<size_t>(b) * L + l) * H + h]) - max_l)
              : 0.0f;
        w_row[l] = e;
        local_sum += e;
    }
    float total_sum = block_reduce_sum_smem<BLOCK_DIM>(local_sum, s_red[1]);
    float inv_sum = 1.0f / fmaxf(total_sum, 1e-30f);

    // Pass 3: normalize weights into 64-element SMEM tiles and accumulate weighted x_norm in parallel
    __shared__ float s_w_tile[64];
    for (int d_base = 0; d_base < d_head; d_base += BLOCK_DIM) {
        int d = d_base + tid;
        float acc = 0.0f;
        for (int l0 = 0; l0 < L; l0 += 64) {
            int tile_len = (L - l0 < 64) ? (L - l0) : 64;
            if (tid < tile_len) {
                float wv = w_row[l0 + tid];
                if (d_base == 0) {
                    wv *= inv_sum;
                    w_row[l0 + tid] = wv;
                }
                s_w_tile[tid] = wv;
            }
            __syncthreads();

            if (d < d_head) {
                for (int j = 0; j < tile_len; ++j) {
                    float wv = s_w_tile[j];
                    if (wv > 0.0f) {
                        acc += wv * __bfloat162float(
                                        x_norm[(static_cast<size_t>(b) * L + l0 + j) * D +
                                               h * d_head + d]);
                    }
                }
            }
            __syncthreads();
        }
        if (d < d_head) {
            pooled[static_cast<size_t>(b) * D + h * d_head + d] = __float2bfloat16(acc);
        }
    }
}

__global__ void masked_attn_pool_bwd_kernel(const bf16* __restrict__ dpooled,
                                            const bf16* __restrict__ x_norm,
                                            const float* __restrict__ weights,
                                            const uint8_t* __restrict__ mask,
                                            bf16* __restrict__ dx_norm, bf16* __restrict__ dlogits,
                                            int B, int L, int H, int d_head) {
    // 4 warps/CTA (128 threads); supports arbitrary L and arbitrary d_head with only 2 barriers
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= H || b >= B) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int D = H * d_head;

    const bf16* dp_row = dpooled + static_cast<size_t>(b) * D + h * d_head;
    const float* w_row = weights + (static_cast<size_t>(b) * H + h) * L;
    const uint8_t* m_row = (mask != nullptr) ? (mask + static_cast<size_t>(b) * L) : nullptr;

    constexpr int kSmemDpMax = 256;
    constexpr int kSmemDwMax = 512;
    __shared__ float s_dp[kSmemDpMax];
    __shared__ float s_dw[kSmemDwMax];
    __shared__ float s_warp_dot[4];

    bool cache_dp = (d_head <= kSmemDpMax);
    if (cache_dp) {
        for (int d = tid; d < d_head; d += 128) {
            s_dp[d] = __bfloat162float(dp_row[d]);
        }
        __syncthreads();
    }

    // Pass 1: warp-parallel over l -> write dx_norm, compute dw[l] and partial dot = sum w[l]*dw[l]
    float warp_dot = 0.0f;
    for (int l = wid; l < L; l += 4) {
        float wv = w_row[l];
        size_t x_off = (static_cast<size_t>(b) * L + l) * D + h * d_head;
        float dw_l = 0.0f;
        for (int d = lane; d < d_head; d += 32) {
            float dpv = cache_dp ? s_dp[d] : __bfloat162float(dp_row[d]);
            dx_norm[x_off + d] = __float2bfloat16(wv * dpv);
            if (wv != 0.0f) {
                dw_l += dpv * __bfloat162float(x_norm[x_off + d]);
            }
        }
        dw_l = warp_reduce_sum(dw_l);
        if (lane == 0) {
            warp_dot += wv * dw_l;
            if (l < kSmemDwMax) s_dw[l] = dw_l;
        }
    }

    if (lane == 0) s_warp_dot[wid] = warp_dot;
    __syncthreads();
    float dot = s_warp_dot[0] + s_warp_dot[1] + s_warp_dot[2] + s_warp_dot[3];

    // Pass 2: write dlogits[b, l, h]
    if (L <= kSmemDwMax) {
        for (int l = tid; l < L; l += 128) {
            bool m = (m_row == nullptr) || (m_row[l] != 0);
            float wv = w_row[l];
            float dl = (m && wv != 0.0f) ? (wv * (s_dw[l] - dot)) : 0.0f;
            dlogits[(static_cast<size_t>(b) * L + l) * H + h] = __float2bfloat16(dl);
        }
    } else {
        for (int l = wid; l < L; l += 4) {
            bool m = (m_row == nullptr) || (m_row[l] != 0);
            float wv = w_row[l];
            float dw_l = 0.0f;
            if (m && wv != 0.0f) {
                if (l < kSmemDwMax) {
                    dw_l = s_dw[l];
                } else {
                    size_t x_off = (static_cast<size_t>(b) * L + l) * D + h * d_head;
                    for (int d = lane; d < d_head; d += 32) {
                        float dpv = cache_dp ? s_dp[d] : __bfloat162float(dp_row[d]);
                        dw_l += dpv * __bfloat162float(x_norm[x_off + d]);
                    }
                    dw_l = warp_reduce_sum(dw_l);
                }
            }
            if (lane == 0) {
                float dl = (m && wv != 0.0f) ? (wv * (dw_l - dot)) : 0.0f;
                dlogits[(static_cast<size_t>(b) * L + l) * H + h] = __float2bfloat16(dl);
            }
        }
    }
}

}  // namespace

void sinusoidal_timestep_256_fwd(CudaContext& ctx, const float* t, bf16* out, int B, int dim,
                                 float* zero_two_slots) {
    if (B <= 0 || dim <= 0) return;
    if ((dim & 1) != 0) {
        throw std::invalid_argument("sinusoidal_timestep_256_fwd requires even dim >= 2");
    }
    int threads = std::min(dim / 2, 256);
    sinusoidal_timestep_kernel<<<B, threads, 0, ctx.stream>>>(t, out, B, dim, zero_two_slots);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void add_bf16(CudaContext& ctx, const bf16* a, const bf16* b, bf16* out, size_t n) {
    if (n == 0) return;
    if (is_aligned16(a) && is_aligned16(b) && is_aligned16(out)) {
        size_t items = (n >> 3) + ((n & 7ULL) ? 1ULL : 0ULL);
        int blocks = static_cast<int>(ceil_div(items, 256ULL));
        add_bf16_vec_kernel<<<blocks, 256, 0, ctx.stream>>>(a, b, out, n);
    } else {
        int blocks = static_cast<int>(ceil_div(n, 256ULL));
        add_bf16_scalar_kernel<<<blocks, 256, 0, ctx.stream>>>(a, b, out, n);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void add_inplace_bf16(CudaContext& ctx, bf16* dst, const bf16* src, size_t n) {
    if (n == 0) return;
    if (is_aligned16(dst) && is_aligned16(src)) {
        size_t items = (n >> 3) + ((n & 7ULL) ? 1ULL : 0ULL);
        int blocks = static_cast<int>(ceil_div(items, 256ULL));
        add_inplace_bf16_vec_kernel<<<blocks, 256, 0, ctx.stream>>>(dst, src, n);
    } else {
        int blocks = static_cast<int>(ceil_div(n, 256ULL));
        add_inplace_bf16_scalar_kernel<<<blocks, 256, 0, ctx.stream>>>(dst, src, n);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_fwd(CudaContext& ctx, const bf16* x, const bf16* weight, bf16* y, float* rstd,
                 int rows, int D, float eps) {
    if (rows <= 0 || D <= 0) return;
    if ((D & 7) == 0 && D <= 2048 && is_aligned16(x) && is_aligned16(weight) && is_aligned16(y)) {
        if (D <= 256) {
            rmsnorm_fwd_vec_kernel<32><<<rows, 32, 0, ctx.stream>>>(x, weight, y, rstd, rows, D,
                                                                    eps);
        } else if (D <= 512) {
            rmsnorm_fwd_vec_kernel<64><<<rows, 64, 0, ctx.stream>>>(x, weight, y, rstd, rows, D,
                                                                    eps);
        } else if (D <= 1024) {
            rmsnorm_fwd_vec_kernel<128><<<rows, 128, 0, ctx.stream>>>(x, weight, y, rstd, rows, D,
                                                                      eps);
        } else {
            rmsnorm_fwd_vec_kernel<256><<<rows, 256, 0, ctx.stream>>>(x, weight, y, rstd, rows, D,
                                                                      eps);
        }
    } else {
        rmsnorm_fwd_general_kernel<<<rows, 256, 0, ctx.stream>>>(x, weight, y, rstd, rows, D, eps);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, const bf16* weight,
                 const float* rstd, bf16* dx, bf16* dweight, int rows, int D) {
    if (rows <= 0 || D <= 0) return;
    float* dw_f32 = ctx.ensure_norm_bwd_scratch(static_cast<size_t>(D));
    UDIT_CUDA_CHECK(cudaMemsetAsync(dw_f32, 0, static_cast<size_t>(D) * sizeof(float), ctx.stream));

    if ((D & 7) == 0 && D <= 2048 && is_aligned16(dy) && is_aligned16(x) && is_aligned16(weight) &&
        is_aligned16(dx)) {
        int num_blocks = std::min(rows, 64);
        if (D <= 256) {
            rmsnorm_bwd_vec_kernel<32><<<num_blocks, 32, 0, ctx.stream>>>(dy, x, weight, rstd, dx,
                                                                          dw_f32, rows, D);
        } else if (D <= 512) {
            rmsnorm_bwd_vec_kernel<64><<<num_blocks, 64, 0, ctx.stream>>>(dy, x, weight, rstd, dx,
                                                                          dw_f32, rows, D);
        } else if (D <= 1024) {
            rmsnorm_bwd_vec_kernel<128><<<num_blocks, 128, 0, ctx.stream>>>(dy, x, weight, rstd, dx,
                                                                            dw_f32, rows, D);
        } else {
            rmsnorm_bwd_vec_kernel<256><<<num_blocks, 256, 0, ctx.stream>>>(dy, x, weight, rstd, dx,
                                                                            dw_f32, rows, D);
        }
    } else {
        rmsnorm_bwd_general_kernel<<<rows, 256, 0, ctx.stream>>>(dy, x, weight, rstd, dx, dw_f32,
                                                                 rows, D);
    }

    add_f32_to_bf16_kernel<<<static_cast<int>(ceil_div(static_cast<size_t>(D), 256ULL)), 256, 0,
                             ctx.stream>>>(dweight, dw_f32, D);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_fwd(CudaContext& ctx, const bf16* x, const bf16* w, const bf16* global_mod,
                       const bf16* table_mod, int mod_stride, int g_slot, int b_slot, bf16* y,
                       float* rstd, int B, int T, int D, float eps, float* out_amax_opt) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(B));
    if ((D & 7) == 0 && D <= 2048 && is_aligned16(x) && is_aligned16(w) &&
        is_aligned16(global_mod) && is_aligned16(table_mod) && is_aligned16(y)) {
        if (out_amax_opt != nullptr) {
            if (D <= 256) {
                rmsnorm_adaln_fwd_vec_kernel<32, true, false><<<grid, 32, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps,
                    out_amax_opt);
            } else if (D <= 512) {
                rmsnorm_adaln_fwd_vec_kernel<64, true, false><<<grid, 64, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps,
                    out_amax_opt);
            } else if (D <= 1024) {
                rmsnorm_adaln_fwd_vec_kernel<128, true, false><<<grid, 128, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps,
                    out_amax_opt);
            } else {
                rmsnorm_adaln_fwd_vec_kernel<256, true, false><<<grid, 256, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps,
                    out_amax_opt);
            }
        } else {
            if (D <= 256) {
                rmsnorm_adaln_fwd_vec_kernel<32, false, false><<<grid, 32, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps);
            } else if (D <= 512) {
                rmsnorm_adaln_fwd_vec_kernel<64, false, false><<<grid, 64, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps);
            } else if (D <= 1024) {
                rmsnorm_adaln_fwd_vec_kernel<128, false, false><<<grid, 128, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps);
            } else {
                rmsnorm_adaln_fwd_vec_kernel<256, false, false><<<grid, 256, 0, ctx.stream>>>(
                    x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps);
            }
        }
    } else {
        rmsnorm_adaln_fwd_general_kernel<<<grid, 256, 0, ctx.stream>>>(
            x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y, rstd, B, T, D, eps,
            out_amax_opt);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_mxfp8_fwd(CudaContext& ctx, const bf16* x, const bf16* w,
                             const bf16* global_mod, const bf16* table_mod, int mod_stride,
                             int g_slot, int b_slot, fp8_e4m3* q_out, uint8_t* sf_out, int B, int T,
                             int D, float eps) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    if (D > 2048 || (D % 128) != 0 || ((B * T) % 128) != 0 || !is_aligned16(x) ||
        !is_aligned16(w) || !is_aligned16(global_mod) || !is_aligned16(table_mod) ||
        !is_aligned8(q_out)) {
        throw std::invalid_argument(
            "rmsnorm_adaln_mxfp8_fwd requires D<=2048, D%128==0, (B*T)%128==0, aligned buffers");
    }
    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(B));
    if (D <= 256) {
        rmsnorm_adaln_fwd_vec_kernel<32, false, true><<<grid, 32, 0, ctx.stream>>>(
            x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, nullptr, nullptr, B, T, D, eps,
            nullptr, q_out, sf_out);
    } else if (D <= 512) {
        rmsnorm_adaln_fwd_vec_kernel<64, false, true><<<grid, 64, 0, ctx.stream>>>(
            x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, nullptr, nullptr, B, T, D, eps,
            nullptr, q_out, sf_out);
    } else if (D <= 1024) {
        rmsnorm_adaln_fwd_vec_kernel<128, false, true><<<grid, 128, 0, ctx.stream>>>(
            x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, nullptr, nullptr, B, T, D, eps,
            nullptr, q_out, sf_out);
    } else {
        rmsnorm_adaln_fwd_vec_kernel<256, false, true><<<grid, 256, 0, ctx.stream>>>(
            x, w, global_mod, table_mod, mod_stride, g_slot, b_slot, nullptr, nullptr, B, T, D, eps,
            nullptr, q_out, sf_out);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void uskip_rmsnorm_adaln_fwd(CudaContext& ctx, const bf16* prev, const bf16* skip, const bf16* gate,
                             const bf16* w, const bf16* global_mod, const bf16* table_mod,
                             int mod_stride, int g_slot, int b_slot, bf16* x_out, bf16* y_out,
                             float* rstd, int B, int L, int N_img, int D, bool visual_only,
                             float eps, float* out_amax_opt) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    bool aligned = is_aligned16(prev) && is_aligned16(skip) && is_aligned16(gate) &&
                   is_aligned16(w) && is_aligned16(global_mod) && is_aligned16(table_mod) &&
                   (x_out == nullptr || is_aligned16(x_out)) && is_aligned16(y_out);
    if ((D & 7) == 0 && D <= 2048 && aligned) {
        dim3 grid(static_cast<unsigned>(N_tot), static_cast<unsigned>(B));
        if (out_amax_opt != nullptr) {
            if (D <= 256) {
                uskip_rmsnorm_adaln_fwd_vec_kernel<32, true, false><<<grid, 32, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            } else if (D <= 512) {
                uskip_rmsnorm_adaln_fwd_vec_kernel<64, true, false><<<grid, 64, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            } else if (D <= 1024) {
                uskip_rmsnorm_adaln_fwd_vec_kernel<128, true, false><<<grid, 128, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            } else {
                uskip_rmsnorm_adaln_fwd_vec_kernel<256, true, false><<<grid, 256, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            }
        } else {
            if (D <= 256) {
                uskip_rmsnorm_adaln_fwd_vec_kernel<32, false, false><<<grid, 32, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps);
            } else if (D <= 512) {
                uskip_rmsnorm_adaln_fwd_vec_kernel<64, false, false><<<grid, 64, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps);
            } else if (D <= 1024) {
                uskip_rmsnorm_adaln_fwd_vec_kernel<128, false, false><<<grid, 128, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps);
            } else {
                uskip_rmsnorm_adaln_fwd_vec_kernel<256, false, false><<<grid, 256, 0, ctx.stream>>>(
                    prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out,
                    y_out, rstd, B, L, N_tot, D, visual_only, eps);
            }
        }
    } else {
        if (x_out == nullptr) {
            throw std::invalid_argument(
                "uskip_rmsnorm_adaln_fwd fallback requires non-null x_out");
        }
        uskip_add_fwd(ctx, prev, skip, gate, x_out, B, L, N_img, D, visual_only);
        rmsnorm_adaln_fwd(ctx, x_out, w, global_mod, table_mod, mod_stride, g_slot, b_slot, y_out,
                          rstd, B, N_tot, D, eps, out_amax_opt);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void uskip_rmsnorm_adaln_mxfp8_fwd(CudaContext& ctx, const bf16* prev, const bf16* skip,
                                   const bf16* gate, const bf16* w, const bf16* global_mod,
                                   const bf16* table_mod, int mod_stride, int g_slot, int b_slot,
                                   bf16* x_out, fp8_e4m3* q_out, uint8_t* sf_out, int B, int L,
                                   int N_img, int D, bool visual_only, float eps) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    if (D > 2048 || (D % 128) != 0 || ((B * N_tot) % 128) != 0 || !is_aligned16(prev) ||
        !is_aligned16(skip) || !is_aligned16(gate) || !is_aligned16(w) ||
        !is_aligned16(global_mod) || !is_aligned16(table_mod) ||
        (x_out != nullptr && !is_aligned16(x_out)) || !is_aligned8(q_out)) {
        throw std::invalid_argument(
            "uskip_rmsnorm_adaln_mxfp8_fwd requires D<=2048, D%128==0, (B*N_tot)%128==0, aligned buffers");
    }
    dim3 grid(static_cast<unsigned>(N_tot), static_cast<unsigned>(B));
    if (D <= 256) {
        uskip_rmsnorm_adaln_fwd_vec_kernel<32, false, true><<<grid, 32, 0, ctx.stream>>>(
            prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out, nullptr,
            nullptr, B, L, N_tot, D, visual_only, eps, nullptr, q_out, sf_out);
    } else if (D <= 512) {
        uskip_rmsnorm_adaln_fwd_vec_kernel<64, false, true><<<grid, 64, 0, ctx.stream>>>(
            prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out, nullptr,
            nullptr, B, L, N_tot, D, visual_only, eps, nullptr, q_out, sf_out);
    } else if (D <= 1024) {
        uskip_rmsnorm_adaln_fwd_vec_kernel<128, false, true><<<grid, 128, 0, ctx.stream>>>(
            prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out, nullptr,
            nullptr, B, L, N_tot, D, visual_only, eps, nullptr, q_out, sf_out);
    } else {
        uskip_rmsnorm_adaln_fwd_vec_kernel<256, false, true><<<grid, 256, 0, ctx.stream>>>(
            prev, skip, gate, w, global_mod, table_mod, mod_stride, g_slot, b_slot, x_out, nullptr,
            nullptr, B, L, N_tot, D, visual_only, eps, nullptr, q_out, sf_out);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_rmsnorm_adaln_fwd(CudaContext& ctx, const bf16* x, const bf16* h,
                                      const bf16* res_global_mod, const bf16* res_table_mod,
                                      int res_mod_stride, int a_slot, const bf16* norm_w,
                                      const bf16* norm_global_mod, const bf16* norm_table_mod,
                                      int norm_mod_stride, int g_slot, int b_slot, bf16* res_out,
                                      bf16* norm_out, float* rstd, int B, int T, int D, float eps,
                                      float* out_amax_opt) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(B));
    bool aligned = is_aligned16(x) && is_aligned16(h) && is_aligned16(res_global_mod) &&
                   is_aligned16(res_table_mod) && is_aligned16(norm_w) &&
                   is_aligned16(norm_global_mod) && is_aligned16(norm_table_mod) &&
                   (res_out == nullptr || is_aligned16(res_out)) && is_aligned16(norm_out);
    if ((D & 7) == 0 && D <= 2048 && aligned) {
        if (out_amax_opt != nullptr) {
            if (D <= 256) {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<32, true, false>
                    <<<grid, 32, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps, out_amax_opt);
            } else if (D <= 512) {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<64, true, false>
                    <<<grid, 64, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps, out_amax_opt);
            } else if (D <= 1024) {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<128, true, false>
                    <<<grid, 128, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps, out_amax_opt);
            } else {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<256, true, false>
                    <<<grid, 256, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps, out_amax_opt);
            }
        } else {
            if (D <= 256) {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<32, false, false>
                    <<<grid, 32, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps);
            } else if (D <= 512) {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<64, false, false>
                    <<<grid, 64, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps);
            } else if (D <= 1024) {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<128, false, false>
                    <<<grid, 128, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps);
            } else {
                gated_residual_rmsnorm_adaln_fwd_vec_kernel<256, false, false>
                    <<<grid, 256, 0, ctx.stream>>>(
                        x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w,
                        norm_global_mod, norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out,
                        norm_out, rstd, B, T, D, eps);
            }
        }
    } else {
        gated_residual_rmsnorm_adaln_fwd_general_kernel<<<grid, 256, 0, ctx.stream>>>(
            x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w, norm_global_mod,
            norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out, norm_out, rstd, B, T, D, eps,
            out_amax_opt);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_rmsnorm_adaln_mxfp8_fwd(
    CudaContext& ctx, const bf16* x, const bf16* h, const bf16* res_global_mod,
    const bf16* res_table_mod, int res_mod_stride, int a_slot, const bf16* norm_w,
    const bf16* norm_global_mod, const bf16* norm_table_mod, int norm_mod_stride, int g_slot,
    int b_slot, bf16* res_out, fp8_e4m3* q_out, uint8_t* sf_out, int B, int T, int D, float eps) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    if (D > 2048 || (D % 128) != 0 || ((B * T) % 128) != 0 || !is_aligned16(x) ||
        !is_aligned16(h) || !is_aligned16(res_global_mod) || !is_aligned16(res_table_mod) ||
        !is_aligned16(norm_w) || !is_aligned16(norm_global_mod) || !is_aligned16(norm_table_mod) ||
        (res_out != nullptr && !is_aligned16(res_out)) || !is_aligned8(q_out)) {
        throw std::invalid_argument(
            "gated_residual_rmsnorm_adaln_mxfp8_fwd requires D<=2048, D%128==0, (B*T)%128==0, aligned buffers");
    }
    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(B));
    if (D <= 256) {
        gated_residual_rmsnorm_adaln_fwd_vec_kernel<32, false, true><<<grid, 32, 0, ctx.stream>>>(
            x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w, norm_global_mod,
            norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out, nullptr, nullptr, B, T, D,
            eps, nullptr, q_out, sf_out);
    } else if (D <= 512) {
        gated_residual_rmsnorm_adaln_fwd_vec_kernel<64, false, true><<<grid, 64, 0, ctx.stream>>>(
            x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w, norm_global_mod,
            norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out, nullptr, nullptr, B, T, D,
            eps, nullptr, q_out, sf_out);
    } else if (D <= 1024) {
        gated_residual_rmsnorm_adaln_fwd_vec_kernel<128, false, true><<<grid, 128, 0, ctx.stream>>>(
            x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w, norm_global_mod,
            norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out, nullptr, nullptr, B, T, D,
            eps, nullptr, q_out, sf_out);
    } else {
        gated_residual_rmsnorm_adaln_fwd_vec_kernel<256, false, true><<<grid, 256, 0, ctx.stream>>>(
            x, h, res_global_mod, res_table_mod, res_mod_stride, a_slot, norm_w, norm_global_mod,
            norm_table_mod, norm_mod_stride, g_slot, b_slot, res_out, nullptr, nullptr, B, T, D,
            eps, nullptr, q_out, sf_out);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_uskip_rmsnorm_adaln_fwd(
    CudaContext& ctx, const bf16* res_x, const bf16* res_h, const bf16* res_global_mod,
    const bf16* res_table_mod, int res_mod_stride, int a_slot, const bf16* skip, const bf16* gate,
    const bf16* norm_w, const bf16* norm_global_mod, const bf16* norm_table_mod,
    int norm_mod_stride, int g_slot, int b_slot, bf16* x_out, bf16* y_out, float* rstd, int B,
    int L, int N_img, int D, bool visual_only, float eps, float* out_amax_opt) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    bool aligned = is_aligned16(res_x) && is_aligned16(res_h) && is_aligned16(res_global_mod) &&
                   is_aligned16(res_table_mod) && is_aligned16(skip) && is_aligned16(gate) &&
                   is_aligned16(norm_w) && is_aligned16(norm_global_mod) &&
                   is_aligned16(norm_table_mod) && (x_out == nullptr || is_aligned16(x_out)) &&
                   is_aligned16(y_out);
    if ((D & 7) == 0 && D <= 2048 && aligned) {
        dim3 grid(static_cast<unsigned>(N_tot), static_cast<unsigned>(B));
        if (out_amax_opt != nullptr) {
            if (D <= 256) {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<32, true, false>
                    <<<grid, 32, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            } else if (D <= 512) {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<64, true, false>
                    <<<grid, 64, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            } else if (D <= 1024) {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<128, true, false>
                    <<<grid, 128, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            } else {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<256, true, false>
                    <<<grid, 256, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps, out_amax_opt);
            }
        } else {
            if (D <= 256) {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<32, false, false>
                    <<<grid, 32, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps);
            } else if (D <= 512) {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<64, false, false>
                    <<<grid, 64, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps);
            } else if (D <= 1024) {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<128, false, false>
                    <<<grid, 128, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps);
            } else {
                gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<256, false, false>
                    <<<grid, 256, 0, ctx.stream>>>(
                        res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot, skip,
                        gate, norm_w, norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                        b_slot, x_out, y_out, rstd, B, L, N_tot, D, visual_only, eps);
            }
        }
    } else {
        if (x_out == nullptr) {
            throw std::invalid_argument(
                "gated_residual_uskip_rmsnorm_adaln_fwd fallback requires non-null x_out");
        }
        gated_residual_fwd(ctx, res_x, res_h, res_global_mod, res_table_mod, res_mod_stride, a_slot,
                           x_out, B, N_tot, D);
        uskip_rmsnorm_adaln_fwd(ctx, x_out, skip, gate, norm_w, norm_global_mod, norm_table_mod,
                                norm_mod_stride, g_slot, b_slot, x_out, y_out, rstd, B, L, N_img, D,
                                visual_only, eps, out_amax_opt);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_uskip_rmsnorm_adaln_mxfp8_fwd(
    CudaContext& ctx, const bf16* res_x, const bf16* res_h, const bf16* res_global_mod,
    const bf16* res_table_mod, int res_mod_stride, int a_slot, const bf16* skip, const bf16* gate,
    const bf16* norm_w, const bf16* norm_global_mod, const bf16* norm_table_mod,
    int norm_mod_stride, int g_slot, int b_slot, bf16* x_out, fp8_e4m3* q_out, uint8_t* sf_out,
    int B, int L, int N_img, int D, bool visual_only, float eps) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    if (D > 2048 || (D % 128) != 0 || ((B * N_tot) % 128) != 0 || !is_aligned16(res_x) ||
        !is_aligned16(res_h) || !is_aligned16(res_global_mod) || !is_aligned16(res_table_mod) ||
        !is_aligned16(skip) || !is_aligned16(gate) || !is_aligned16(norm_w) ||
        !is_aligned16(norm_global_mod) || !is_aligned16(norm_table_mod) ||
        (x_out != nullptr && !is_aligned16(x_out)) || !is_aligned8(q_out)) {
        throw std::invalid_argument(
            "gated_residual_uskip_rmsnorm_adaln_mxfp8_fwd requires D<=2048, D%128==0, (B*N_tot)%128==0, aligned buffers");
    }
    dim3 grid(static_cast<unsigned>(N_tot), static_cast<unsigned>(B));
    if (D <= 256) {
        gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<32, false, true>
            <<<grid, 32, 0, ctx.stream>>>(res_x, res_h, res_global_mod, res_table_mod,
                                          res_mod_stride, a_slot, skip, gate, norm_w,
                                          norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                                          b_slot, x_out, nullptr, nullptr, B, L, N_tot, D,
                                          visual_only, eps, nullptr, q_out, sf_out);
    } else if (D <= 512) {
        gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<64, false, true>
            <<<grid, 64, 0, ctx.stream>>>(res_x, res_h, res_global_mod, res_table_mod,
                                          res_mod_stride, a_slot, skip, gate, norm_w,
                                          norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                                          b_slot, x_out, nullptr, nullptr, B, L, N_tot, D,
                                          visual_only, eps, nullptr, q_out, sf_out);
    } else if (D <= 1024) {
        gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<128, false, true>
            <<<grid, 128, 0, ctx.stream>>>(res_x, res_h, res_global_mod, res_table_mod,
                                           res_mod_stride, a_slot, skip, gate, norm_w,
                                           norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                                           b_slot, x_out, nullptr, nullptr, B, L, N_tot, D,
                                           visual_only, eps, nullptr, q_out, sf_out);
    } else {
        gated_residual_uskip_rmsnorm_adaln_fwd_vec_kernel<256, false, true>
            <<<grid, 256, 0, ctx.stream>>>(res_x, res_h, res_global_mod, res_table_mod,
                                           res_mod_stride, a_slot, skip, gate, norm_w,
                                           norm_global_mod, norm_table_mod, norm_mod_stride, g_slot,
                                           b_slot, x_out, nullptr, nullptr, B, L, N_tot, D,
                                           visual_only, eps, nullptr, q_out, sf_out);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, const bf16* w,
                       const bf16* global_mod, const bf16* table_mod, const float* rstd,
                       int mod_stride, int g_slot, int b_slot, bf16* dx, bf16* dw,
                       bf16* dglobal_mod, bf16* dtable_mod, int B, int T, int D) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    size_t tmp_floats = static_cast<size_t>(D) + 2ULL * static_cast<size_t>(B) * D;
    float* tmp = ctx.ensure_norm_bwd_scratch(tmp_floats);
    UDIT_CUDA_CHECK(cudaMemsetAsync(tmp, 0, tmp_floats * sizeof(float), ctx.stream));

    float* dw_f32 = tmp;
    float* dgg_f32 = dw_f32 + D;
    float* dgb_f32 = dgg_f32 + static_cast<size_t>(B) * D;

    if ((D & 7) == 0 && D <= 2048 && is_aligned16(dy) && is_aligned16(x) && is_aligned16(w) &&
        is_aligned16(global_mod) && is_aligned16(table_mod) && is_aligned16(dx)) {
        int P = std::min(T, 32);
        dim3 grid(static_cast<unsigned>(P), static_cast<unsigned>(B));
        if (D <= 256) {
            rmsnorm_adaln_bwd_vec_kernel<32><<<grid, 32, 0, ctx.stream>>>(
                dy, x, w, global_mod, table_mod, rstd, mod_stride, g_slot, b_slot, dx, dw_f32,
                dgg_f32, dgb_f32, B, T, D);
        } else if (D <= 512) {
            rmsnorm_adaln_bwd_vec_kernel<64><<<grid, 64, 0, ctx.stream>>>(
                dy, x, w, global_mod, table_mod, rstd, mod_stride, g_slot, b_slot, dx, dw_f32,
                dgg_f32, dgb_f32, B, T, D);
        } else if (D <= 1024) {
            rmsnorm_adaln_bwd_vec_kernel<128><<<grid, 128, 0, ctx.stream>>>(
                dy, x, w, global_mod, table_mod, rstd, mod_stride, g_slot, b_slot, dx, dw_f32,
                dgg_f32, dgb_f32, B, T, D);
        } else {
            rmsnorm_adaln_bwd_vec_kernel<256><<<grid, 256, 0, ctx.stream>>>(
                dy, x, w, global_mod, table_mod, rstd, mod_stride, g_slot, b_slot, dx, dw_f32,
                dgg_f32, dgb_f32, B, T, D);
        }
    } else {
        dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(B));
        rmsnorm_adaln_bwd_general_kernel<<<grid, 256, 0, ctx.stream>>>(
            dy, x, w, global_mod, table_mod, rstd, mod_stride, g_slot, b_slot, dx, dw_f32, dgg_f32,
            dgb_f32, B, T, D);
    }

    int blk_d = static_cast<int>(ceil_div(static_cast<size_t>(D), 256ULL));
    rmsnorm_adaln_bwd_epilogue_kernel<<<blk_d, 256, 0, ctx.stream>>>(
        dw, dglobal_mod, dtable_mod, dw_f32, dgg_f32, dgb_f32, B, mod_stride, g_slot, b_slot, D);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_fwd(CudaContext& ctx, const bf16* x, const bf16* h, const bf16* global_mod,
                        const bf16* table_mod, int mod_stride, int a_slot, bf16* out, int B, int T,
                        int D) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    if ((D & 7) == 0 && is_aligned16(x) && is_aligned16(h) && is_aligned16(global_mod) &&
        is_aligned16(table_mod) && is_aligned16(out)) {
        int D8 = D >> 3;
        int bx = std::min(D8, 256);
        int by = (bx <= 128) ? (256 / bx) : 1;
        dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(T), static_cast<size_t>(by))),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D8), static_cast<size_t>(bx))),
                  static_cast<unsigned>(B));
        gated_residual_fwd_vec_kernel<<<grid, block, 0, ctx.stream>>>(
            x, h, global_mod, table_mod, mod_stride, a_slot, out, B, T, D);
    } else {
        int bx = std::min(D, 256);
        int by = (bx <= 128) ? (256 / bx) : 1;
        dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(T), static_cast<size_t>(by))),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D), static_cast<size_t>(bx))),
                  static_cast<unsigned>(B));
        gated_residual_fwd_scalar_kernel<<<grid, block, 0, ctx.stream>>>(
            x, h, global_mod, table_mod, mod_stride, a_slot, out, B, T, D);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gated_residual_bwd(CudaContext& ctx, const bf16* dout, const bf16* h, const bf16* global_mod,
                        const bf16* table_mod, int mod_stride, int a_slot, bf16* dx, bf16* dh,
                        bf16* dglobal_mod, bf16* dtable_mod, int B, int T, int D) {
    if (B <= 0 || T <= 0 || D <= 0) return;
    size_t tmp_floats = static_cast<size_t>(B) * D;
    float* dga_f32 = ctx.ensure_norm_bwd_scratch(tmp_floats);
    UDIT_CUDA_CHECK(cudaMemsetAsync(dga_f32, 0, tmp_floats * sizeof(float), ctx.stream));

    int P = std::min(T, 32);
    if ((D & 7) == 0 && is_aligned16(dout) && is_aligned16(h) && is_aligned16(global_mod) &&
        is_aligned16(table_mod) && is_aligned16(dx) && is_aligned16(dh)) {
        int D8 = D >> 3;
        int bx = std::min(D8, 256);
        dim3 grid(static_cast<unsigned>(P),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D8), static_cast<size_t>(bx))),
                  static_cast<unsigned>(B));
        gated_residual_bwd_vec_kernel<<<grid, bx, 0, ctx.stream>>>(
            dout, h, global_mod, table_mod, mod_stride, a_slot, dx, dh, dga_f32, B, T, D);
    } else {
        int bx = std::min(D, 256);
        dim3 grid(static_cast<unsigned>(P),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D), static_cast<size_t>(bx))),
                  static_cast<unsigned>(B));
        gated_residual_bwd_scalar_kernel<<<grid, bx, 0, ctx.stream>>>(
            dout, h, global_mod, table_mod, mod_stride, a_slot, dx, dh, dga_f32, B, T, D);
    }

    int blk_d = static_cast<int>(ceil_div(static_cast<size_t>(D), 256ULL));
    gated_residual_bwd_epilogue_kernel<<<blk_d, 256, 0, ctx.stream>>>(
        dglobal_mod, dtable_mod, dga_f32, B, mod_stride, a_slot, D);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void uskip_add_fwd(CudaContext& ctx, const bf16* prev, const bf16* skip, const bf16* gate,
                   bf16* out, int B, int L, int N_img, int D, bool visual_only) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    if ((D & 7) == 0 && is_aligned16(prev) && is_aligned16(skip) && is_aligned16(gate) &&
        is_aligned16(out)) {
        int D8 = D >> 3;
        int bx = std::min(D8, 256);
        int by = (bx <= 128) ? (256 / bx) : 1;
        dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
        dim3 grid(
            static_cast<unsigned>(ceil_div(static_cast<size_t>(N_tot), static_cast<size_t>(by))),
            static_cast<unsigned>(ceil_div(static_cast<size_t>(D8), static_cast<size_t>(bx))),
            static_cast<unsigned>(B));
        uskip_add_fwd_vec_kernel<<<grid, block, 0, ctx.stream>>>(prev, skip, gate, out, B, L, N_tot,
                                                                 D, visual_only);
    } else {
        int bx = std::min(D, 256);
        int by = (bx <= 128) ? (256 / bx) : 1;
        dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
        dim3 grid(
            static_cast<unsigned>(ceil_div(static_cast<size_t>(N_tot), static_cast<size_t>(by))),
            static_cast<unsigned>(ceil_div(static_cast<size_t>(D), static_cast<size_t>(bx))),
            static_cast<unsigned>(B));
        uskip_add_fwd_scalar_kernel<<<grid, block, 0, ctx.stream>>>(prev, skip, gate, out, B, L,
                                                                    N_tot, D, visual_only);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void uskip_add_bwd(CudaContext& ctx, const bf16* dout, const bf16* skip, const bf16* gate,
                   bf16* dprev, bf16* dskip, bf16* dgate, int B, int L, int N_img, int D,
                   bool visual_only) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    float* dg_f32 = ctx.ensure_norm_bwd_scratch(static_cast<size_t>(D));
    UDIT_CUDA_CHECK(cudaMemsetAsync(dg_f32, 0, static_cast<size_t>(D) * sizeof(float), ctx.stream));

    int Pn = std::min(N_tot, 32);
    if ((D & 7) == 0 && is_aligned16(dout) && is_aligned16(skip) && is_aligned16(gate) &&
        is_aligned16(dprev) && is_aligned16(dskip)) {
        int D8 = D >> 3;
        int bx = std::min(D8, 256);
        dim3 grid(static_cast<unsigned>(Pn),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D8), static_cast<size_t>(bx))),
                  static_cast<unsigned>(B));
        uskip_add_bwd_vec_kernel<<<grid, bx, 0, ctx.stream>>>(dout, skip, gate, dprev, dskip,
                                                              dg_f32, B, L, N_tot, D, visual_only);
    } else {
        int bx = std::min(D, 256);
        dim3 grid(static_cast<unsigned>(Pn),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D), static_cast<size_t>(bx))),
                  static_cast<unsigned>(B));
        uskip_add_bwd_scalar_kernel<<<grid, bx, 0, ctx.stream>>>(
            dout, skip, gate, dprev, dskip, dg_f32, B, L, N_tot, D, visual_only);
    }

    add_f32_to_bf16_kernel<<<static_cast<int>(ceil_div(static_cast<size_t>(D), 256ULL)), 256, 0,
                             ctx.stream>>>(dgate, dg_f32, D);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void prepare_3d_mrope_cache(CudaContext& ctx, const uint8_t* text_mask, int B, int L, int H_32,
                            int W_32, RopeScalingMode rope_mode, int base_grid, float theta,
                            bool is_1d_text_only, float* cos_sin_out, int* l_valid_out) {
    int N_tot = is_1d_text_only ? L : (L + H_32 * W_32);
    if (B <= 0 || N_tot <= 0) return;

    int* lv_ptr = (l_valid_out != nullptr) ? l_valid_out : ctx.ensure_l_valid(static_cast<size_t>(B));
    compute_l_valid_kernel<<<B, 256, 0, ctx.stream>>>(text_mask, lv_ptr, B, L);
    UDIT_CUDA_CHECK(cudaGetLastError());

    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(N_tot), 4ULL)),
              static_cast<unsigned>(B));
    fill_3d_mrope_cos_sin_kernel<<<grid, 128, 0, ctx.stream>>>(
        lv_ptr, cos_sin_out, B, L, N_tot, H_32, W_32, rope_mode, base_grid, theta, is_1d_text_only);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_3d_mrope_fwd(CudaContext& ctx, const bf16* qkv, const bf16* q_norm_w,
                             const bf16* k_norm_w, const uint8_t* text_mask, bf16* Q_out,
                             bf16* K_out, bf16* V_out, float* q_rstd, float* k_rstd, int B, int L,
                             int H_32, int W_32, int H, RopeScalingMode rope_mode, int base_grid,
                             float theta, bool is_1d_text_only, const float* cos_sin_cache) {
    int N_tot = is_1d_text_only ? L : (L + H_32 * W_32);
    int total_heads = B * N_tot * H;
    if (total_heads <= 0) return;

    if (cos_sin_cache == nullptr) {
        float* cs_buf = ctx.ensure_rope_cos_sin(static_cast<size_t>(B) * N_tot * 64ULL);
        int* lv_buf = ctx.ensure_l_valid(static_cast<size_t>(B));
        prepare_3d_mrope_cache(ctx, text_mask, B, L, H_32, W_32, rope_mode, base_grid, theta,
                               is_1d_text_only, cs_buf, lv_buf);
        cos_sin_cache = cs_buf;
    }

    int blocks = static_cast<int>(ceil_div(static_cast<size_t>(total_heads), 4ULL));
    qk_rmsnorm_3d_mrope_fwd_kernel<<<blocks, 128, 0, ctx.stream>>>(
        qkv, q_norm_w, k_norm_w, cos_sin_cache, Q_out, K_out, V_out, q_rstd, k_rstd, total_heads,
        H);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_3d_mrope_fp8_fwd(CudaContext& ctx, const bf16* qkv, const bf16* q_norm_w,
                                 const bf16* k_norm_w, const uint8_t* text_mask, fp8_e4m3* Q_fp8,
                                 fp8_e4m3* K_fp8, fp8_e4m3* V_fp8_T, float* q_scales,
                                 float* k_scales, float* v_scales, int B, int L, int H_32, int W_32,
                                 int H, RopeScalingMode rope_mode, int base_grid, float theta,
                                 bool is_1d_text_only, const float* cos_sin_cache) {
    int N_tot = is_1d_text_only ? L : (L + H_32 * W_32);
    if (B <= 0 || N_tot <= 0 || H <= 0) return;

    if (cos_sin_cache == nullptr) {
        float* cs_buf = ctx.ensure_rope_cos_sin(static_cast<size_t>(B) * N_tot * 64ULL);
        int* lv_buf = ctx.ensure_l_valid(static_cast<size_t>(B));
        prepare_3d_mrope_cache(ctx, text_mask, B, L, H_32, W_32, rope_mode, base_grid, theta,
                               is_1d_text_only, cs_buf, lv_buf);
        cos_sin_cache = cs_buf;
    }

    int num_tiles = (N_tot + 63) / 64;
    dim3 grid(static_cast<unsigned>(num_tiles), static_cast<unsigned>(B * H));
    qk_rmsnorm_3d_mrope_fp8_fwd_kernel<<<grid, 256, 0, ctx.stream>>>(
        qkv, q_norm_w, k_norm_w, cos_sin_cache, text_mask, Q_fp8, K_fp8, V_fp8_T, q_scales,
        k_scales, v_scales, B, N_tot, L, H, num_tiles);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_3d_mrope_bwd(CudaContext& ctx, const bf16* dQ, const bf16* dK, const bf16* dV,
                             const bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                             const float* q_rstd, const float* k_rstd, const uint8_t* text_mask,
                             bf16* dqkv, bf16* dq_norm_w, bf16* dk_norm_w, int B, int L, int H_32,
                             int W_32, int H, RopeScalingMode rope_mode, int base_grid, float theta,
                             bool is_1d_text_only, const float* cos_sin_cache) {
    int N_tot = is_1d_text_only ? L : (L + H_32 * W_32);
    int BN = B * N_tot;
    if (BN <= 0 || H <= 0) return;

    if (cos_sin_cache == nullptr) {
        float* cs_buf = ctx.ensure_rope_cos_sin(static_cast<size_t>(BN) * 64ULL);
        int* lv_buf = ctx.ensure_l_valid(static_cast<size_t>(B));
        prepare_3d_mrope_cache(ctx, text_mask, B, L, H_32, W_32, rope_mode, base_grid, theta,
                               is_1d_text_only, cs_buf, lv_buf);
        cos_sin_cache = cs_buf;
    }

    int D = H * 64;
    float* tmp = ctx.ensure_norm_bwd_scratch(static_cast<size_t>(2 * D));
    UDIT_CUDA_CHECK(cudaMemsetAsync(tmp, 0, static_cast<size_t>(2 * D) * sizeof(float), ctx.stream));

    int P = std::min(BN, 32);
    dim3 grid(static_cast<unsigned>(P),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(H), 4ULL)));
    qk_rmsnorm_3d_mrope_bwd_kernel<<<grid, 128, 0, ctx.stream>>>(
        dQ, dK, dV, qkv, q_norm_w, k_norm_w, q_rstd, k_rstd, cos_sin_cache, dqkv, tmp, tmp + D, BN,
        H);
    UDIT_CUDA_CHECK(cudaGetLastError());

    int blk_d = static_cast<int>(ceil_div(static_cast<size_t>(D), 256ULL));
    qk_rmsnorm_bwd_epilogue_kernel<<<blk_d, 256, 0, ctx.stream>>>(dq_norm_w, dk_norm_w, tmp,
                                                                  tmp + D, D);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void swiglu_fwd(CudaContext& ctx, const bf16* gate_up, bf16* out, int rows, int d_ffn,
                float* out_amax_opt) {
    if (rows <= 0 || d_ffn <= 0) return;
    if ((d_ffn & 7) == 0 && is_aligned16(gate_up) && is_aligned16(out)) {
        int d8 = d_ffn >> 3;
        // Power-of-2 bx ensures bx * by == 256 (8 full warps) for warp-safe TRACK_AMAX reduction
        unsigned bx = 16;
        while (bx < static_cast<unsigned>(d8) && bx < 256U) bx <<= 1;
        unsigned by = 256U / bx;
        dim3 block(bx, by);
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(rows), by)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(d8), bx)));
        if (out_amax_opt != nullptr) {
            swiglu_fwd_vec_kernel<true>
                <<<grid, block, 0, ctx.stream>>>(gate_up, out, rows, d_ffn, out_amax_opt);
        } else {
            swiglu_fwd_vec_kernel<false><<<grid, block, 0, ctx.stream>>>(gate_up, out, rows, d_ffn);
        }
    } else {
        unsigned bx = 16;
        while (bx < static_cast<unsigned>(d_ffn) && bx < 256U) bx <<= 1;
        unsigned by = 256U / bx;
        dim3 block(bx, by);
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(rows), by)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(d_ffn), bx)));
        swiglu_fwd_scalar_kernel<<<grid, block, 0, ctx.stream>>>(gate_up, out, rows, d_ffn,
                                                                 out_amax_opt);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void swiglu_mxfp8_fwd(CudaContext& ctx, const bf16* gate_up, fp8_e4m3* q_out, uint8_t* sf_out,
                      int rows, int d_ffn) {
    if (rows <= 0 || d_ffn <= 0) return;
    if ((rows % 128) != 0 || (d_ffn % 128) != 0 || !is_aligned16(gate_up) || !is_aligned8(q_out)) {
        throw std::invalid_argument(
            "swiglu_mxfp8_fwd requires rows%128==0, d_ffn%128==0, aligned buffers");
    }
    int k_blocks = d_ffn >> 5;
    int threads_per_row = k_blocks << 2;
    unsigned bx = 16;
    while (bx < static_cast<unsigned>(threads_per_row) && bx < 256U) bx <<= 1;
    unsigned by = 256U / bx;
    unsigned gx = static_cast<unsigned>(ceil_div(static_cast<size_t>(threads_per_row), bx));
    unsigned gy =
        static_cast<unsigned>(std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL));
    swiglu_mxfp8_fwd_kernel<<<dim3(gx, gy), dim3(bx, by), 0, ctx.stream>>>(gate_up, q_out, sf_out,
                                                                           rows, d_ffn);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void swiglu_bwd(CudaContext& ctx, const bf16* dout, const bf16* gate_up, bf16* dgate_up, int rows,
                int d_ffn) {
    if (rows <= 0 || d_ffn <= 0) return;
    if ((d_ffn & 7) == 0 && is_aligned16(dout) && is_aligned16(gate_up) && is_aligned16(dgate_up)) {
        int d8 = d_ffn >> 3;
        int bx = std::min(d8, 256);
        int by = (bx <= 128) ? (256 / bx) : 1;
        dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
        dim3 grid(
            static_cast<unsigned>(ceil_div(static_cast<size_t>(rows), static_cast<size_t>(by))),
            static_cast<unsigned>(ceil_div(static_cast<size_t>(d8), static_cast<size_t>(bx))));
        swiglu_bwd_vec_kernel<<<grid, block, 0, ctx.stream>>>(dout, gate_up, dgate_up, rows, d_ffn);
    } else {
        int bx = std::min(d_ffn, 256);
        int by = (bx <= 128) ? (256 / bx) : 1;
        dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
        dim3 grid(
            static_cast<unsigned>(ceil_div(static_cast<size_t>(rows), static_cast<size_t>(by))),
            static_cast<unsigned>(ceil_div(static_cast<size_t>(d_ffn), static_cast<size_t>(bx))));
        swiglu_bwd_scalar_kernel<<<grid, block, 0, ctx.stream>>>(dout, gate_up, dgate_up, rows,
                                                                 d_ffn);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void silu_fwd(CudaContext& ctx, const bf16* x, bf16* y, size_t n) {
    if (n == 0) return;
    if (is_aligned16(x) && is_aligned16(y)) {
        size_t items = (n >> 3) + ((n & 7ULL) ? 1ULL : 0ULL);
        silu_fwd_vec_kernel<<<static_cast<int>(ceil_div(items, 256ULL)), 256, 0, ctx.stream>>>(
            x, y, n);
    } else {
        silu_fwd_scalar_kernel<<<static_cast<int>(ceil_div(n, 256ULL)), 256, 0, ctx.stream>>>(
            x, y, n);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void silu_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, bf16* dx, size_t n) {
    if (n == 0) return;
    if (is_aligned16(dy) && is_aligned16(x) && is_aligned16(dx)) {
        size_t items = (n >> 3) + ((n & 7ULL) ? 1ULL : 0ULL);
        silu_bwd_vec_kernel<<<static_cast<int>(ceil_div(items, 256ULL)), 256, 0, ctx.stream>>>(
            dy, x, dx, n);
    } else {
        silu_bwd_scalar_kernel<<<static_cast<int>(ceil_div(n, 256ULL)), 256, 0, ctx.stream>>>(
            dy, x, dx, n);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gelu_fwd(CudaContext& ctx, const bf16* x, bf16* y, size_t n, float* out_amax_opt) {
    if (n == 0) return;
    if (is_aligned16(x) && is_aligned16(y)) {
        size_t items = (n >> 3) + ((n & 7ULL) ? 1ULL : 0ULL);
        int blocks = static_cast<int>(ceil_div(items, 256ULL));
        if (out_amax_opt != nullptr) {
            gelu_fwd_vec_kernel<true><<<blocks, 256, 0, ctx.stream>>>(x, y, n, out_amax_opt);
        } else {
            gelu_fwd_vec_kernel<false><<<blocks, 256, 0, ctx.stream>>>(x, y, n);
        }
    } else {
        gelu_fwd_scalar_kernel<<<static_cast<int>(ceil_div(n, 256ULL)), 256, 0, ctx.stream>>>(
            x, y, n, out_amax_opt);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gelu_mxfp8_fwd(CudaContext& ctx, const bf16* x, fp8_e4m3* q_out, uint8_t* sf_out, int rows,
                    int K) {
    if (rows <= 0 || K <= 0) return;
    if ((rows % 128) != 0 || (K % 128) != 0 || !is_aligned16(x) || !is_aligned8(q_out)) {
        throw std::invalid_argument(
            "gelu_mxfp8_fwd requires rows%128==0, K%128==0, aligned buffers");
    }
    int k_blocks = K >> 5;
    int threads_per_row = k_blocks << 2;
    unsigned bx = 16;
    while (bx < static_cast<unsigned>(threads_per_row) && bx < 256U) bx <<= 1;
    unsigned by = 256U / bx;
    unsigned gx = static_cast<unsigned>(ceil_div(static_cast<size_t>(threads_per_row), bx));
    unsigned gy =
        static_cast<unsigned>(std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL));
    gelu_mxfp8_fwd_kernel<<<dim3(gx, gy), dim3(bx, by), 0, ctx.stream>>>(x, q_out, sf_out, rows, K);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void gelu_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, bf16* dx, size_t n) {
    if (n == 0) return;
    if (is_aligned16(dy) && is_aligned16(x) && is_aligned16(dx)) {
        size_t items = (n >> 3) + ((n & 7ULL) ? 1ULL : 0ULL);
        gelu_bwd_vec_kernel<<<static_cast<int>(ceil_div(items, 256ULL)), 256, 0, ctx.stream>>>(
            dy, x, dx, n);
    } else {
        gelu_bwd_scalar_kernel<<<static_cast<int>(ceil_div(n, 256ULL)), 256, 0, ctx.stream>>>(
            dy, x, dx, n);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void masked_attn_pool_fwd(CudaContext& ctx, const bf16* x_norm, const bf16* logits,
                          const uint8_t* mask, bf16* pooled, float* weights_out, int B, int L,
                          int H, int d_head) {
    if (B <= 0 || H <= 0 || d_head <= 0) return;
    dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(B));
    if (d_head <= 64) {
        masked_attn_pool_fwd_kernel<64><<<grid, 64, 0, ctx.stream>>>(
            x_norm, logits, mask, pooled, weights_out, B, L, H, d_head);
    } else if (d_head <= 128) {
        masked_attn_pool_fwd_kernel<128><<<grid, 128, 0, ctx.stream>>>(
            x_norm, logits, mask, pooled, weights_out, B, L, H, d_head);
    } else {
        masked_attn_pool_fwd_kernel<256><<<grid, 256, 0, ctx.stream>>>(
            x_norm, logits, mask, pooled, weights_out, B, L, H, d_head);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void masked_attn_pool_bwd(CudaContext& ctx, const bf16* dpooled, const bf16* x_norm,
                          const float* weights, const uint8_t* mask, bf16* dx_norm, bf16* dlogits,
                          int B, int L, int H, int d_head) {
    if (B <= 0 || H <= 0 || d_head <= 0 || L <= 0) return;
    dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(B));
    masked_attn_pool_bwd_kernel<<<grid, 128, 0, ctx.stream>>>(
        dpooled, x_norm, weights, mask, dx_norm, dlogits, B, L, H, d_head);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace udit
