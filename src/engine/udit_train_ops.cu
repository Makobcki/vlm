/**
 * @file udit_train_ops.cu
 * @brief Native Blackwell sm_120f C-ABI CUDA kernels for PyTorch training:
 *        - cuBLASLt MXFP8 (VEC32_UE8M0, 128x4 swizzled scales) GEMM with cached
 *          top-16 autotuned heuristics and direct beta=0.0/1.0 accumulation into BF16 grads.
 *        - High-occupancy SMEM-tiled NHWC Depthwise 7x7 Conv2d (fwd, dgrad with optional
 *          fused residual-gradient add epilogue, and single-pass-read wgrad with direct
 *          overwrite/accumulate into BF16 weight gradients).
 */

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

using bf16 = __nv_bfloat16;
using fp8_e4m3 = __nv_fp8_e4m3;

constexpr size_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

inline bool is_aligned(const void* ptr, size_t align) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1ULL)) == 0ULL;
}

inline size_t ceil_div(size_t a, size_t b) { return (a + b - 1ULL) / b; }

struct LtKey {
    int m;
    int n;
    int k;
    int has_beta;

    bool operator==(const LtKey& o) const {
        return m == o.m && n == o.n && k == o.k && has_beta == o.has_beta;
    }
};

struct LtKeyHash {
    size_t operator()(const LtKey& k) const {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](int v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.m);
        mix(k.n);
        mix(k.k);
        mix(k.has_beta);
        return h;
    }
};

struct LtEntry {
    bool valid = false;
    bool beta_supported = true;
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;

    ~LtEntry() {
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
    }
    LtEntry() = default;
    LtEntry(const LtEntry&) = delete;
    LtEntry& operator=(const LtEntry&) = delete;
};

struct TrainOpsContext {
    int device_id = 0;
    std::mutex mu;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t mxfp8_desc = nullptr;
    void* lt_workspace = nullptr;
    float* dw_scratch = nullptr;
    size_t dw_scratch_elems = 0;
    float* db_scratch = nullptr;
    size_t db_scratch_elems = 0;
    std::unordered_map<LtKey, std::unique_ptr<LtEntry>, LtKeyHash> algo_cache;

    explicit TrainOpsContext(int dev) : device_id(dev) {
        cudaSetDevice(dev);
        cublasLtCreate(&cublas_lt);
        cudaMalloc(&lt_workspace, kWorkspaceBytes);
        if (cublasLtMatmulDescCreate(&mxfp8_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
            CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t opT = CUBLAS_OP_T;
            cublasOperation_t opN = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                           sizeof(opT));
            cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                           sizeof(opN));
            cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                           &scale_mode, sizeof(scale_mode));
            cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                           &scale_mode, sizeof(scale_mode));
        }
    }

    ~TrainOpsContext() {
        cudaSetDevice(device_id);
        algo_cache.clear();
        if (mxfp8_desc) cublasLtMatmulDescDestroy(mxfp8_desc);
        if (db_scratch) cudaFree(db_scratch);
        if (dw_scratch) cudaFree(dw_scratch);
        if (lt_workspace) cudaFree(lt_workspace);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
    }

    TrainOpsContext(const TrainOpsContext&) = delete;
    TrainOpsContext& operator=(const TrainOpsContext&) = delete;

    float* ensure_dw_scratch(size_t elems) {
        if (elems > dw_scratch_elems) {
            if (dw_scratch) cudaFree(dw_scratch);
            size_t alloc_elems = std::max(elems, static_cast<size_t>(49 * 1024));
            if (cudaMalloc(&dw_scratch, alloc_elems * sizeof(float)) != cudaSuccess) {
                dw_scratch = nullptr;
                dw_scratch_elems = 0;
                return nullptr;
            }
            dw_scratch_elems = alloc_elems;
        }
        return dw_scratch;
    }

    float* ensure_db_scratch(size_t elems) {
        if (elems > db_scratch_elems) {
            if (db_scratch) cudaFree(db_scratch);
            size_t alloc_elems = std::max(elems, static_cast<size_t>(64 * 2048));
            if (cudaMalloc(&db_scratch, alloc_elems * sizeof(float)) != cudaSuccess) {
                db_scratch = nullptr;
                db_scratch_elems = 0;
                return nullptr;
            }
            db_scratch_elems = alloc_elems;
        }
        return db_scratch;
    }
};

TrainOpsContext* get_device_context() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    thread_local int tl_dev = -1;
    thread_local TrainOpsContext* tl_ctx = nullptr;
    if (tl_dev == dev && tl_ctx != nullptr) return tl_ctx;

    static std::mutex g_mu;
    static std::unordered_map<int, std::unique_ptr<TrainOpsContext>> g_contexts;
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_contexts.find(dev);
    if (it == g_contexts.end()) {
        auto ctx = std::make_unique<TrainOpsContext>(dev);
        auto* raw = ctx.get();
        g_contexts.emplace(dev, std::move(ctx));
        tl_dev = dev;
        tl_ctx = raw;
        return raw;
    }
    tl_dev = dev;
    tl_ctx = it->second.get();
    return tl_ctx;
}

struct FastLtSlot {
    int dev = -1;
    LtKey key{0, 0, 0, -1};
    LtEntry* entry = nullptr;
};

constexpr size_t kFastLtSlots = 64;

inline FastLtSlot* get_fast_lt_slots() {
    thread_local FastLtSlot slots[kFastLtSlots]{};
    return slots;
}

inline LtEntry* lookup_fast_lt(int dev, const LtKey& key) {
    const auto* slots = get_fast_lt_slots();
    size_t idx = LtKeyHash{}(key) & (kFastLtSlots - 1);
    const auto& s = slots[idx];
    if (s.dev == dev && s.entry != nullptr && s.key == key) return s.entry;
    return nullptr;
}

inline void store_fast_lt(int dev, const LtKey& key, LtEntry* entry) {
    auto* slots = get_fast_lt_slots();
    size_t idx = LtKeyHash{}(key) & (kFastLtSlots - 1);
    slots[idx] = FastLtSlot{dev, key, entry};
}

// ----------------------------------------------------------------------------
// BF16 in-place axpy fallback: dst[i] = dst[i] + beta * src[i]
// ----------------------------------------------------------------------------
__global__ void bf16_add_inplace_kernel(bf16* __restrict__ dst, const bf16* __restrict__ src,
                                        float beta, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n2 = n >> 1;
    if (idx < n2) {
        __nv_bfloat162 dv = reinterpret_cast<const __nv_bfloat162*>(dst)[idx];
        __nv_bfloat162 sv = reinterpret_cast<const __nv_bfloat162*>(src)[idx];
        float2 df = __bfloat1622float2(dv);
        float2 sf = __bfloat1622float2(sv);
        reinterpret_cast<__nv_bfloat162*>(dst)[idx] =
            __floats2bfloat162_rn(sf.x + beta * df.x, sf.y + beta * df.y);
    } else if (idx == n2 && (n & 1ULL)) {
        size_t last = n - 1ULL;
        dst[last] =
            __float2bfloat16(__bfloat162float(src[last]) + beta * __bfloat162float(dst[last]));
    }
}

// ----------------------------------------------------------------------------
// High-occupancy BF16x2 8x16x32 Depthwise 7x7 Conv2d (fwd & bwd_data + optional add)
// ----------------------------------------------------------------------------
template <bool IS_BWD_DATA, bool ADD_RESIDUAL>
__global__ void __launch_bounds__(256, 3)
    dwconv7x7_nhwc_t8x16_c32_kernel(const bf16* __restrict__ in, const bf16* __restrict__ w,
                                    bf16* __restrict__ out, const bf16* __restrict__ add_in,
                                    int B, int H, int W, int C) {
    __shared__ alignas(16) __nv_bfloat162 s_in[14][22][16];
    __shared__ alignas(8) float2 s_w[49][16];

    int tc = threadIdx.x & 15;     // 0..15 -> 2 channels (c0 + 2*tc, c0 + 2*tc + 1)
    int xhalf = threadIdx.x >> 4;  // 0..1  -> ox_base = 0 or 8
    int ty = threadIdx.y;          // 0..7  -> 1 output row
    int tid = ty * 32 + threadIdx.x;

    int c0 = blockIdx.x * 32;
    int tile_x0 = blockIdx.y * 16;
    int tiles_h = (H + 7) >> 3;
    int total_bh_tiles = B * tiles_h;

    for (int idx = tid; idx < 49 * 16; idx += 256) {
        int k = idx >> 4;
        int p = idx & 15;
        int c_even = c0 + (p << 1);
        int k_dst = IS_BWD_DATA ? (48 - k) : k;
        s_w[k_dst][p] = make_float2(__bfloat162float(w[static_cast<size_t>(c_even) * 49 + k]),
                                    __bfloat162float(w[static_cast<size_t>(c_even + 1) * 49 + k]));
    }

    for (int bz = blockIdx.z; bz < total_bh_tiles; bz += gridDim.z) {
        int b = bz / tiles_h;
        int tile_y0 = (bz - b * tiles_h) * 8;

        for (int idx = tid; idx < 308 * 4; idx += 256) {
            int pix = idx >> 2;
            int v = idx & 3;
            int sy = pix / 22;
            int sx = pix - sy * 22;
            int iy = tile_y0 - 3 + sy;
            int ix = tile_x0 - 3 + sx;
            uint4 val = make_uint4(0U, 0U, 0U, 0U);
            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                size_t off = ((static_cast<size_t>(b) * H + iy) * W + ix) * C + c0 + (v << 3);
                val = *reinterpret_cast<const uint4*>(in + off);
            }
            *reinterpret_cast<uint4*>(&s_in[sy][sx][v << 2]) = val;
        }
        __syncthreads();

        int py = tile_y0 + ty;
        int ox_base = xhalf << 3;
        if (py < H) {
            float accx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float accy[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ky = 0; ky < 7; ++ky) {
                int sy = ty + ky;
                float rx[14], ry[14];
#pragma unroll
                for (int sx = 0; sx < 14; ++sx) {
                    float2 f = __bfloat1622float2(s_in[sy][ox_base + sx][tc]);
                    rx[sx] = f.x;
                    ry[sx] = f.y;
                }
#pragma unroll
                for (int kx = 0; kx < 7; ++kx) {
                    float2 wf = s_w[ky * 7 + kx][tc];
#pragma unroll
                    for (int ox = 0; ox < 8; ++ox) {
                        accx[ox] = fmaf(rx[ox + kx], wf.x, accx[ox]);
                        accy[ox] = fmaf(ry[ox + kx], wf.y, accy[ox]);
                    }
                }
            }
            size_t row_base = (static_cast<size_t>(b) * H + py) * W * C + c0 + (tc << 1);
#pragma unroll
            for (int ox = 0; ox < 8; ++ox) {
                int px = tile_x0 + ox_base + ox;
                if (px < W) {
                    size_t dst_off = row_base + static_cast<size_t>(px) * C;
                    float ox_val = accx[ox];
                    float oy_val = accy[ox];
                    if constexpr (ADD_RESIDUAL) {
                        float2 af = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(add_in + dst_off));
                        ox_val += af.x;
                        oy_val += af.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(out + dst_off) =
                        __floats2bfloat162_rn(ox_val, oy_val);
                }
            }
        }

        if (bz + static_cast<int>(gridDim.z) < total_bh_tiles) __syncthreads();
    }
}

template <bool IS_BWD_DATA, bool VEC8_IN, bool ADD_RESIDUAL>
__global__ void dwconv7x7_nhwc_tiled_kernel(const bf16* __restrict__ in,
                                            const bf16* __restrict__ w, bf16* __restrict__ out,
                                            const bf16* __restrict__ add_in, int B, int H, int W,
                                            int C) {
    __shared__ alignas(16) bf16 s_in[14][14][32];
    __shared__ float s_w[49][32];

    int tc = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 32 + tc;

    int c0 = blockIdx.x * 32;
    int tile_x0 = blockIdx.y * 8;
    int tiles_h = (H + 7) >> 3;
    int total_bh_tiles = B * tiles_h;

    for (int idx = tid; idx < 49 * 32; idx += 256) {
        int ch = idx / 49;
        int k = idx - ch * 49;
        int c_idx = c0 + ch;
        float wv = (c_idx < C) ? __bfloat162float(w[static_cast<size_t>(c_idx) * 49 + k]) : 0.0f;
        int k_dst = IS_BWD_DATA ? (48 - k) : k;
        s_w[k_dst][ch] = wv;
    }

    for (int bz = blockIdx.z; bz < total_bh_tiles; bz += gridDim.z) {
        int b = bz / tiles_h;
        int tile_y0 = (bz - b * tiles_h) * 8;

        if constexpr (VEC8_IN) {
            for (int idx = tid; idx < 196 * 4; idx += 256) {
                int pix = idx >> 2;
                int v = idx & 3;
                int sy = pix / 14;
                int sx = pix - sy * 14;
                int iy = tile_y0 - 3 + sy;
                int ix = tile_x0 - 3 + sx;
                int c_base = c0 + (v << 3);
                uint4 val = make_uint4(0U, 0U, 0U, 0U);
                if (iy >= 0 && iy < H && ix >= 0 && ix < W && c_base < C) {
                    size_t off = ((static_cast<size_t>(b) * H + iy) * W + ix) * C + c_base;
                    val = *reinterpret_cast<const uint4*>(in + off);
                }
                *reinterpret_cast<uint4*>(&s_in[sy][sx][v << 3]) = val;
            }
        } else {
            for (int idx = tid; idx < 196 * 32; idx += 256) {
                int pix = idx >> 5;
                int ch = idx & 31;
                int sy = pix / 14;
                int sx = pix - sy * 14;
                int iy = tile_y0 - 3 + sy;
                int ix = tile_x0 - 3 + sx;
                int c_idx = c0 + ch;
                bf16 val = __float2bfloat16(0.0f);
                if (iy >= 0 && iy < H && ix >= 0 && ix < W && c_idx < C) {
                    val = in[((static_cast<size_t>(b) * H + iy) * W + ix) * C + c_idx];
                }
                s_in[sy][sx][ch] = val;
            }
        }
        __syncthreads();

        int py = tile_y0 + ty;
        int c_out = c0 + tc;
        if (py < H && c_out < C) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ky = 0; ky < 7; ++ky) {
                int sy = ty + ky;
                float row_x[14];
#pragma unroll
                for (int sx = 0; sx < 14; ++sx) {
                    row_x[sx] = __bfloat162float(s_in[sy][sx][tc]);
                }
#pragma unroll
                for (int kx = 0; kx < 7; ++kx) {
                    float wv = s_w[ky * 7 + kx][tc];
#pragma unroll
                    for (int ox = 0; ox < 8; ++ox) {
                        acc[ox] = fmaf(row_x[ox + kx], wv, acc[ox]);
                    }
                }
            }
            size_t row_base = (static_cast<size_t>(b) * H + py) * W * C + c_out;
#pragma unroll
            for (int ox = 0; ox < 8; ++ox) {
                int px = tile_x0 + ox;
                if (px < W) {
                    size_t dst_off = row_base + static_cast<size_t>(px) * C;
                    float ov = acc[ox];
                    if constexpr (ADD_RESIDUAL) {
                        ov += __bfloat162float(add_in[dst_off]);
                    }
                    out[dst_off] = __float2bfloat16(ov);
                }
            }
        }

        if (bz + static_cast<int>(gridDim.z) < total_bh_tiles) __syncthreads();
    }
}

template <bool VEC8>
__global__ void dwconv7x7_nhwc_bwd_weight_tiled_kernel(const bf16* __restrict__ dy,
                                                       const bf16* __restrict__ x,
                                                       float* __restrict__ scratch_k_c, int B,
                                                       int H, int W, int C) {
    __shared__ alignas(16) bf16 s_x[14][14][32];
    __shared__ alignas(16) bf16 s_dy[8][8][32];

    int tc = threadIdx.x;    // 0..31 -> channel offset
    int ky = threadIdx.y;    // 0..6  -> filter row owned by this warp
    int tid = ky * 32 + tc;  // 0..223

    int c0 = blockIdx.x * 32;
    int tile_x0 = blockIdx.y * 8;
    int tiles_h = (H + 7) >> 3;
    int total_bh_tiles = B * tiles_h;

    float acc[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int bz = blockIdx.z; bz < total_bh_tiles; bz += gridDim.z) {
        int b = bz / tiles_h;
        int tile_y0 = (bz - b * tiles_h) * 8;

        if constexpr (VEC8) {
            for (int idx = tid; idx < 196 * 4; idx += 224) {
                int pix = idx >> 2;
                int v = idx & 3;
                int sy = pix / 14;
                int sx = pix - sy * 14;
                int iy = tile_y0 - 3 + sy;
                int ix = tile_x0 - 3 + sx;
                int c_base = c0 + (v << 3);
                uint4 val = make_uint4(0U, 0U, 0U, 0U);
                if (iy >= 0 && iy < H && ix >= 0 && ix < W && c_base < C) {
                    size_t off = ((static_cast<size_t>(b) * H + iy) * W + ix) * C + c_base;
                    val = *reinterpret_cast<const uint4*>(x + off);
                }
                *reinterpret_cast<uint4*>(&s_x[sy][sx][v << 3]) = val;
            }
            for (int idx = tid; idx < 64 * 4; idx += 224) {
                int pix = idx >> 2;
                int v = idx & 3;
                int oy = pix >> 3;
                int ox = pix & 7;
                int py = tile_y0 + oy;
                int px = tile_x0 + ox;
                int c_base = c0 + (v << 3);
                uint4 val = make_uint4(0U, 0U, 0U, 0U);
                if (py < H && px < W && c_base < C) {
                    size_t off = ((static_cast<size_t>(b) * H + py) * W + px) * C + c_base;
                    val = *reinterpret_cast<const uint4*>(dy + off);
                }
                *reinterpret_cast<uint4*>(&s_dy[oy][ox][v << 3]) = val;
            }
        } else {
            for (int idx = tid; idx < 196 * 32; idx += 224) {
                int pix = idx >> 5;
                int ch = idx & 31;
                int sy = pix / 14;
                int sx = pix - sy * 14;
                int iy = tile_y0 - 3 + sy;
                int ix = tile_x0 - 3 + sx;
                int c_idx = c0 + ch;
                bf16 val = __float2bfloat16(0.0f);
                if (iy >= 0 && iy < H && ix >= 0 && ix < W && c_idx < C) {
                    val = x[((static_cast<size_t>(b) * H + iy) * W + ix) * C + c_idx];
                }
                s_x[sy][sx][ch] = val;
            }
            for (int idx = tid; idx < 64 * 32; idx += 224) {
                int pix = idx >> 5;
                int ch = idx & 31;
                int oy = pix >> 3;
                int ox = pix & 7;
                int py = tile_y0 + oy;
                int px = tile_x0 + ox;
                int c_idx = c0 + ch;
                bf16 val = __float2bfloat16(0.0f);
                if (py < H && px < W && c_idx < C) {
                    val = dy[((static_cast<size_t>(b) * H + py) * W + px) * C + c_idx];
                }
                s_dy[oy][ox][ch] = val;
            }
        }
        __syncthreads();

        if (c0 + tc < C) {
#pragma unroll
            for (int oy = 0; oy < 8; ++oy) {
                int sy = oy + ky;
                float row_x[14];
#pragma unroll
                for (int sx = 0; sx < 14; ++sx) {
                    row_x[sx] = __bfloat162float(s_x[sy][sx][tc]);
                }
#pragma unroll
                for (int ox = 0; ox < 8; ++ox) {
                    float dyv = __bfloat162float(s_dy[oy][ox][tc]);
#pragma unroll
                    for (int kx = 0; kx < 7; ++kx) {
                        acc[kx] = fmaf(dyv, row_x[ox + kx], acc[kx]);
                    }
                }
            }
        }

        if (bz + static_cast<int>(gridDim.z) < total_bh_tiles) __syncthreads();
    }

    int c = c0 + tc;
    if (c < C) {
#pragma unroll
        for (int kx = 0; kx < 7; ++kx) {
            int k = ky * 7 + kx;
            atomicAdd(scratch_k_c + static_cast<size_t>(k) * C + c, acc[kx]);
        }
    }
}

template <bool ACCUM>
__global__ void dwconv7x7_store_f32_to_bf16_kernel(const float* __restrict__ scratch_k_c,
                                                   bf16* __restrict__ dw, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * 49;
    if (idx >= total) return;
    int c = idx / 49;
    int k = idx - c * 49;
    float v = scratch_k_c[static_cast<size_t>(k) * C + c];
    if constexpr (ACCUM) {
        v += __bfloat162float(dw[idx]);
    }
    dw[idx] = __float2bfloat16(v);
}

std::unique_ptr<LtEntry> build_mxfp8_entry(TrainOpsContext& ctx, int n_col, int m_col, int k_col,
                                           float alpha, const void* B_fp8, const void* A_fp8,
                                           float beta, void* D_live, cudaStream_t stream) {
    auto entry = std::make_unique<LtEntry>();
    // Col-major view: D_col[n_col, m_col] = B_col[k_col, n_col]^T * A_col[k_col, m_col]
    if (cublasLtMatrixLayoutCreate(&entry->layA, CUDA_R_8F_E4M3, k_col, n_col, k_col) !=
        CUBLAS_STATUS_SUCCESS)
        return entry;
    if (cublasLtMatrixLayoutCreate(&entry->layB, CUDA_R_8F_E4M3, k_col, m_col, k_col) !=
        CUBLAS_STATUS_SUCCESS)
        return entry;
    if (cublasLtMatrixLayoutCreate(&entry->layC, CUDA_R_16BF, n_col, m_col, n_col) !=
        CUBLAS_STATUS_SUCCESS)
        return entry;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return entry;
    size_t ws = kWorkspaceBytes;
    if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                             sizeof(ws)) == CUBLAS_STATUS_SUCCESS) {
        constexpr int kMaxHeur = 32;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(ctx.cublas_lt, ctx.mxfp8_desc, entry->layA, entry->layB,
                                           entry->layC, entry->layC, pref, kMaxHeur, heurs,
                                           &returned) == CUBLAS_STATUS_SUCCESS) {
            int valid_idx[kMaxHeur];
            int n_valid = 0;
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= ws) {
                    valid_idx[n_valid++] = i;
                }
            }
            if (n_valid > 0) {
                entry->valid = true;
                entry->algo = heurs[valid_idx[0]].algo;
                entry->beta_supported = true;

                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusActive;
                bool not_capturing =
                    (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                    (cap_status == cudaStreamCaptureStatusNone);
                const uint64_t macs = static_cast<uint64_t>(n_col) * static_cast<uint64_t>(m_col) *
                                      static_cast<uint64_t>(k_col);

                if (n_valid > 1 && not_capturing && macs >= (1ULL << 24)) {
                    // For beta != 0.0, allocate a temporary scratch buffer so autotuning never
                    // mutates the live gradient tensor D_live.
                    bf16* d_bench_alloc = nullptr;
                    void* d_target = D_live;
                    if (beta != 0.0f) {
                        size_t d_bytes =
                            static_cast<size_t>(n_col) * static_cast<size_t>(m_col) * sizeof(bf16);
                        if (cudaMallocAsync(&d_bench_alloc, d_bytes, stream) == cudaSuccess) {
                            cudaMemsetAsync(d_bench_alloc, 0, d_bytes, stream);
                            d_target = d_bench_alloc;
                        } else {
                            d_target = nullptr;
                        }
                    }

                    if (d_target != nullptr) {
                        cudaEvent_t ev_s = nullptr, ev_e = nullptr;
                        if (cudaEventCreate(&ev_s) == cudaSuccess &&
                            cudaEventCreate(&ev_e) == cudaSuccess) {
                            auto run_search = [&](float test_beta, bool& found_out) {
                                float best_ms = 1e30f;
                                found_out = false;
                                for (int vi = 0; vi < n_valid; ++vi) {
                                    const auto& cand = heurs[valid_idx[vi]].algo;
                                    bool ok = true;
                                    for (int w = 0; w < 2; ++w) {
                                        if (cublasLtMatmul(ctx.cublas_lt, ctx.mxfp8_desc, &alpha,
                                                           B_fp8, entry->layA, A_fp8, entry->layB,
                                                           &test_beta, d_target, entry->layC,
                                                           d_target, entry->layC, &cand,
                                                           ctx.lt_workspace, kWorkspaceBytes,
                                                           stream) != CUBLAS_STATUS_SUCCESS) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if (!ok) continue;
                                    float min_ms = 1e30f;
                                    for (int tr = 0; tr < 3; ++tr) {
                                        if (cudaEventRecord(ev_s, stream) != cudaSuccess) {
                                            ok = false;
                                            break;
                                        }
                                        for (int it = 0; it < 5; ++it) {
                                            if (cublasLtMatmul(
                                                    ctx.cublas_lt, ctx.mxfp8_desc, &alpha, B_fp8,
                                                    entry->layA, A_fp8, entry->layB, &test_beta,
                                                    d_target, entry->layC, d_target, entry->layC,
                                                    &cand, ctx.lt_workspace, kWorkspaceBytes,
                                                    stream) != CUBLAS_STATUS_SUCCESS) {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if (!ok) break;
                                        if (cudaEventRecord(ev_e, stream) != cudaSuccess ||
                                            cudaEventSynchronize(ev_e) != cudaSuccess) {
                                            ok = false;
                                            break;
                                        }
                                        float ms = 0.0f;
                                        if (cudaEventElapsedTime(&ms, ev_s, ev_e) == cudaSuccess) {
                                            if (ms < min_ms) min_ms = ms;
                                        }
                                    }
                                    if (!ok || min_ms >= 1e29f) continue;
                                    if (!found_out || min_ms < best_ms) {
                                        best_ms = min_ms;
                                        entry->algo = cand;
                                        found_out = true;
                                    }
                                }
                            };

                            bool found = false;
                            run_search(beta, found);
                            if (beta != 0.0f && !found) {
                                entry->beta_supported = false;
                                run_search(0.0f, found);
                            }
                        }
                        if (ev_e) cudaEventDestroy(ev_e);
                        if (ev_s) cudaEventDestroy(ev_s);
                    }
                    if (d_bench_alloc != nullptr) {
                        cudaFreeAsync(d_bench_alloc, stream);
                    }
                }
            }
        }
    }
    cublasLtMatmulPreferenceDestroy(pref);
    return entry;
}

// ----------------------------------------------------------------------------
// Native Blackwell sm_120f MXFP8 (VEC32_UE8M0, 128x4 swizzled) Quantizers
// ----------------------------------------------------------------------------
__device__ __forceinline__ size_t mxfp8_sf_off(int row, int kb, int n_kb_tiles) {
    size_t tile_r = static_cast<size_t>(row >> 7);
    size_t tile_k = static_cast<size_t>(kb >> 2);
    int local_r = row & 127;
    int local_k = kb & 3;
    size_t intra = static_cast<size_t>(((local_r & 31) << 4) | ((local_r >> 5) << 2) | local_k);
    return (tile_r * static_cast<size_t>(n_kb_tiles) + tile_k) * 512ULL + intra;
}

__device__ __forceinline__ float max_nan_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? nanf("") : fmaxf(a, b);
}

__device__ __forceinline__ void mxfp8_ue8m0_from_amax(float amax, uint8_t& exp_u8, float& inv_s) {
    if (isnan(amax) || isinf(amax)) {
        exp_u8 = 255;
        inv_s = nanf("");
        return;
    }
    if (amax == 0.0f) {
        exp_u8 = 127;
        inv_s = 0.0f;
        return;
    }
    float raw = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t e_raw = (bits >> 23) & 0xFFu;
    uint32_t e_ceil = e_raw + ((bits & 0x007FFFFFu) != 0u ? 1u : 0u);
    uint32_t e_clamped = (e_ceil < 254u) ? e_ceil : 254u;
    uint32_t inv_bits = (e_clamped == 254u) ? 0x00400000u : ((254u - e_clamped) << 23);
    exp_u8 = static_cast<uint8_t>(e_clamped);
    inv_s = __uint_as_float(inv_bits);
}

__device__ __forceinline__ uint2 pack_8_fp8(const float v[8], float inv_s) {
    __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[0] * inv_s, v[1] * inv_s), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[2] * inv_s, v[3] * inv_s), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[4] * inv_s, v[5] * inv_s), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t q3 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[6] * inv_s, v[7] * inv_s), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                      static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
}

template <bool ALIGNED>
__global__ void __launch_bounds__(256, 4)
    quant_mxfp8_row_cuda_kernel(const bf16* __restrict__ x, fp8_e4m3* __restrict__ q_row,
                                uint8_t* __restrict__ sf_row, int M, int M_pad_row, int M_sf_pad,
                                int K, int Kb_pad, int n_kb_tiles) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int kb = tx >> 2;
    int sub = tx & 3;
    if (kb >= Kb_pad) return;
    int c = (kb << 5) + (sub << 3);
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= M_sf_pad) return;

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    if (r < M && c < K) {
        size_t off = static_cast<size_t>(r) * K + c;
        if constexpr (ALIGNED) {
            uint4 raw = *reinterpret_cast<const uint4*>(x + off);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p2[i]);
                v[2 * i] = f.x;
                v[2 * i + 1] = f.y;
                amax = max_nan_f32(amax, max_nan_f32(fabsf(f.x), fabsf(f.y)));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float f = __bfloat162float(x[off + i]);
                v[i] = f;
                amax = max_nan_f32(amax, fabsf(f));
            }
        }
    }
    amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    uint8_t e;
    float inv_s;
    mxfp8_ue8m0_from_amax(amax, e, inv_s);

    if (r < M_pad_row && c < K) {
        size_t out_off = static_cast<size_t>(r) * K + c;
        uint2 packed = pack_8_fp8(v, inv_s);
        if constexpr (ALIGNED) {
            *reinterpret_cast<uint2*>(q_row + out_off) = packed;
        } else {
            fp8_e4m3 tmp[8];
            std::memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
            for (int i = 0; i < 8; ++i) q_row[out_off + i] = tmp[i];
        }
    }
    if (sub == 0) {
        sf_row[mxfp8_sf_off(r, kb, n_kb_tiles)] = e;
    }
}

template <bool ALIGNED>
__global__ void __launch_bounds__(128, 6)
    quant_mxfp8_dual_32x32_kernel(const bf16* __restrict__ x, fp8_e4m3* __restrict__ q_row,
                                  uint8_t* __restrict__ sf_row, fp8_e4m3* __restrict__ q_t,
                                  uint8_t* __restrict__ sf_col, int M, int M_pad_row, int M_pad,
                                  int K, int K_sf_pad, int Kb_pad, int n_kb_tiles, int n_mb_tiles) {
    __shared__ bf16 s_tile[32][34];
    int tid = threadIdx.x;  // 0..127
    int r_loc = tid >> 2;   // 0..31
    int sub = tid & 3;      // 0..3 -> 8 elements
    int k0 = blockIdx.x * 32;
    int m0 = blockIdx.y * 32;
    int kb = blockIdx.x;
    int mb = blockIdx.y;

    int r = m0 + r_loc;
    int c = k0 + (sub << 3);
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    uint4 raw = make_uint4(0U, 0U, 0U, 0U);
    if (r < M && c < K) {
        size_t off = static_cast<size_t>(r) * K + c;
        if constexpr (ALIGNED) {
            raw = *reinterpret_cast<const uint4*>(x + off);
        } else {
            bf16 tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = x[off + i];
            std::memcpy(&raw, tmp, sizeof(raw));
        }
    }
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = max_nan_f32(amax, max_nan_f32(fabsf(f.x), fabsf(f.y)));
        *reinterpret_cast<__nv_bfloat162*>(&s_tile[r_loc][(sub << 3) + 2 * i]) = p2[i];
    }
    amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    uint8_t e;
    float inv_s;
    mxfp8_ue8m0_from_amax(amax, e, inv_s);

    if (r < M_pad_row && c < K) {
        size_t out_off = static_cast<size_t>(r) * K + c;
        uint2 packed = pack_8_fp8(v, inv_s);
        if constexpr (ALIGNED) {
            *reinterpret_cast<uint2*>(q_row + out_off) = packed;
        } else {
            fp8_e4m3 tmp[8];
            std::memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
            for (int i = 0; i < 8; ++i) q_row[out_off + i] = tmp[i];
        }
    }
    if (sub == 0 && r < M_pad && kb < Kb_pad) {
        sf_row[mxfp8_sf_off(r, kb, n_kb_tiles)] = e;
    }
    __syncthreads();

    int out_r = k0 + r_loc;
    int out_c = m0 + (sub << 3);
    float vc[8];
    float amax_c = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vc[i] = __bfloat162float(s_tile[(sub << 3) + i][r_loc]);
        amax_c = max_nan_f32(amax_c, fabsf(vc[i]));
    }
    amax_c = max_nan_f32(amax_c, __shfl_xor_sync(0xffffffff, amax_c, 2));
    amax_c = max_nan_f32(amax_c, __shfl_xor_sync(0xffffffff, amax_c, 1));
    uint8_t ec;
    float inv_sc;
    mxfp8_ue8m0_from_amax(amax_c, ec, inv_sc);

    if (out_r < K && out_c < M_pad) {
        size_t t_off = static_cast<size_t>(out_r) * M_pad + out_c;
        uint2 packed = pack_8_fp8(vc, inv_sc);
        if constexpr (ALIGNED) {
            *reinterpret_cast<uint2*>(q_t + t_off) = packed;
        } else {
            fp8_e4m3 tmp[8];
            std::memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
            for (int i = 0; i < 8; ++i) q_t[t_off + i] = tmp[i];
        }
    }
    if (sub == 0 && out_r < K_sf_pad) {
        sf_col[mxfp8_sf_off(out_r, mb, n_mb_tiles)] = ec;
    }
}

template <bool ALIGNED>
__global__ void __launch_bounds__(128, 4)
    bias_gelu_quant_mxfp8_row_cuda_kernel(const bf16* __restrict__ x, const bf16* __restrict__ bias,
                                          fp8_e4m3* __restrict__ q_row,
                                          uint8_t* __restrict__ sf_row, int M, int M_pad_row,
                                          int M_sf_pad, int K, int Kb_pad, int n_kb_tiles) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int kb = tx >> 2;
    int sub = tx & 3;
    if (kb >= Kb_pad) return;
    int c = (kb << 5) + (sub << 3);

    float bv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (c < K) {
        if constexpr (ALIGNED) {
            uint4 b_raw = *reinterpret_cast<const uint4*>(bias + c);
            const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fb = __bfloat1622float2(bp2[i]);
                bv[2 * i] = fb.x;
                bv[2 * i + 1] = fb.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) bv[i] = __bfloat162float(bias[c + i]);
        }
    }

    int r_base = (blockIdx.y * blockDim.y + threadIdx.y) * 8;
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        int r = r_base + step;
        if (r >= M_sf_pad) break;
        float g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float amax = 0.0f;
        if (r < M && c < K) {
            size_t off = static_cast<size_t>(r) * K + c;
            uint4 x_raw;
            if constexpr (ALIGNED) {
                x_raw = *reinterpret_cast<const uint4*>(x + off);
            } else {
                bf16 tmp[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) tmp[i] = x[off + i];
                std::memcpy(&x_raw, tmp, sizeof(x_raw));
            }
            const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fx = __bfloat1622float2(xp2[i]);
                float z0 = fx.x + bv[2 * i];
                float z1 = fx.y + bv[2 * i + 1];
                float cdf0 = 0.5f * (1.0f + erff(z0 * 0.7071067811865476f));
                float cdf1 = 0.5f * (1.0f + erff(z1 * 0.7071067811865476f));
                float g0 = (cdf0 == 0.0f) ? 0.0f : z0 * cdf0;
                float g1 = (cdf1 == 0.0f) ? 0.0f : z1 * cdf1;
                g[2 * i] = g0;
                g[2 * i + 1] = g1;
                amax = max_nan_f32(amax, max_nan_f32(fabsf(g0), fabsf(g1)));
            }
        }
        amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        uint8_t e;
        float inv_s;
        mxfp8_ue8m0_from_amax(amax, e, inv_s);
        if (r < M_pad_row && c < K) {
            size_t out_off = static_cast<size_t>(r) * K + c;
            uint2 packed = pack_8_fp8(g, inv_s);
            if constexpr (ALIGNED) {
                *reinterpret_cast<uint2*>(q_row + out_off) = packed;
            } else {
                fp8_e4m3 tmp[8];
                std::memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
                for (int i = 0; i < 8; ++i) q_row[out_off + i] = tmp[i];
            }
        }
        if (sub == 0) {
            sf_row[mxfp8_sf_off(r, kb, n_kb_tiles)] = e;
        }
    }
}

template <bool ALIGNED>
__global__ void __launch_bounds__(128, 6)
    gelu_bwd_quant_mxfp8_dual_gt_cuda_kernel(
        const bf16* __restrict__ dg_in, const bf16* __restrict__ x_in,
        const bf16* __restrict__ b_in, fp8_e4m3* __restrict__ dz_q,
        uint8_t* __restrict__ dz_sf_row, fp8_e4m3* __restrict__ dz_t,
        uint8_t* __restrict__ dz_sf_col, fp8_e4m3* __restrict__ g_t,
        uint8_t* __restrict__ g_sf_col, float* __restrict__ part_db, int M, int M_pad_row,
        int M_pad, int K, int K_sf_pad, int Kb_pad, int n_kb_tiles, int n_mb_tiles) {
    __shared__ bf16 s_dz[32][34];
    __shared__ bf16 s_g[32][34];
    __shared__ float s_b[32];
    __shared__ float s_db[4][32];

    int tid = threadIdx.x;  // 0..127
    int r_loc = tid >> 2;   // 0..31
    int sub = tid & 3;      // 0..3 -> 8 elements
    int k0 = blockIdx.x * 32;
    int kb = blockIdx.x;
    int m_outer = blockIdx.y * 256;

    if (tid < 32) {
        s_b[tid] = (k0 + tid < K) ? __bfloat162float(b_in[k0 + tid]) : 0.0f;
    }
    __syncthreads();

    float b_val[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b_val[i] = s_b[(sub << 3) + i];
    float db_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        int m0 = m_outer + t * 32;
        if (m0 >= M_pad) break;
        int mb = m0 >> 5;
        int r = m0 + r_loc;
        int c = k0 + (sub << 3);
        bool valid = (r < M && c < K);
        uint4 raw_dg = make_uint4(0U, 0U, 0U, 0U);
        uint4 raw_x = make_uint4(0U, 0U, 0U, 0U);
        if (valid) {
            size_t off = static_cast<size_t>(r) * K + c;
            if constexpr (ALIGNED) {
                raw_dg = *reinterpret_cast<const uint4*>(dg_in + off);
                raw_x = *reinterpret_cast<const uint4*>(x_in + off);
            } else {
                bf16 tdg[8], tx[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tdg[i] = dg_in[off + i];
                    tx[i] = x_in[off + i];
                }
                std::memcpy(&raw_dg, tdg, sizeof(raw_dg));
                std::memcpy(&raw_x, tx, sizeof(raw_x));
            }
        }
        const __nv_bfloat162* pdg = reinterpret_cast<const __nv_bfloat162*>(&raw_dg);
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&raw_x);
        float dzv[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fdg = __bfloat1622float2(pdg[i]);
            float2 fx = __bfloat1622float2(px[i]);
            float z0 = fx.x + b_val[2 * i];
            float z1 = fx.y + b_val[2 * i + 1];
            float cdf0 = 0.5f * (1.0f + erff(z0 * 0.7071067811865476f));
            float cdf1 = 0.5f * (1.0f + erff(z1 * 0.7071067811865476f));
            float pdf0 = 0.3989422804014327f * expf(-0.5f * z0 * z0);
            float pdf1 = 0.3989422804014327f * expf(-0.5f * z1 * z1);
            float dz0 = valid ? fdg.x * (cdf0 + (pdf0 == 0.0f ? 0.0f : z0 * pdf0)) : 0.0f;
            float dz1 = valid ? fdg.y * (cdf1 + (pdf1 == 0.0f ? 0.0f : z1 * pdf1)) : 0.0f;
            float g0 = valid ? (cdf0 == 0.0f ? 0.0f : z0 * cdf0) : 0.0f;
            float g1 = valid ? (cdf1 == 0.0f ? 0.0f : z1 * cdf1) : 0.0f;
            dzv[2 * i] = dz0;
            dzv[2 * i + 1] = dz1;
            db_acc[2 * i] += dz0;
            db_acc[2 * i + 1] += dz1;
            amax = max_nan_f32(amax, max_nan_f32(fabsf(dz0), fabsf(dz1)));
            *reinterpret_cast<__nv_bfloat162*>(&s_dz[r_loc][(sub << 3) + 2 * i]) =
                __floats2bfloat162_rn(dz0, dz1);
            *reinterpret_cast<__nv_bfloat162*>(&s_g[r_loc][(sub << 3) + 2 * i]) =
                __floats2bfloat162_rn(g0, g1);
        }
        amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        uint8_t e;
        float inv_s;
        mxfp8_ue8m0_from_amax(amax, e, inv_s);
        if (r < M_pad_row && c < K) {
            size_t out_off = static_cast<size_t>(r) * K + c;
            uint2 packed = pack_8_fp8(dzv, inv_s);
            if constexpr (ALIGNED) {
                *reinterpret_cast<uint2*>(dz_q + out_off) = packed;
            } else {
                fp8_e4m3 tmp[8];
                std::memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
                for (int i = 0; i < 8; ++i) dz_q[out_off + i] = tmp[i];
            }
        }
        if (sub == 0 && r < M_pad && kb < Kb_pad) {
            dz_sf_row[mxfp8_sf_off(r, kb, n_kb_tiles)] = e;
        }
        __syncthreads();

        int out_r = k0 + r_loc;
        int out_c = m0 + (sub << 3);
        float c_dz[8], c_g[8];
        float am_dz = 0.0f, am_g = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_dz[i] = __bfloat162float(s_dz[(sub << 3) + i][r_loc]);
            c_g[i] = __bfloat162float(s_g[(sub << 3) + i][r_loc]);
            am_dz = max_nan_f32(am_dz, fabsf(c_dz[i]));
            am_g = max_nan_f32(am_g, fabsf(c_g[i]));
        }
        am_dz = max_nan_f32(am_dz, __shfl_xor_sync(0xffffffff, am_dz, 2));
        am_dz = max_nan_f32(am_dz, __shfl_xor_sync(0xffffffff, am_dz, 1));
        am_g = max_nan_f32(am_g, __shfl_xor_sync(0xffffffff, am_g, 2));
        am_g = max_nan_f32(am_g, __shfl_xor_sync(0xffffffff, am_g, 1));
        uint8_t edz, eg;
        float idz, ig;
        mxfp8_ue8m0_from_amax(am_dz, edz, idz);
        mxfp8_ue8m0_from_amax(am_g, eg, ig);
        if (out_r < K && out_c < M_pad) {
            size_t out_off = static_cast<size_t>(out_r) * M_pad + out_c;
            uint2 pdz = pack_8_fp8(c_dz, idz);
            uint2 pg = pack_8_fp8(c_g, ig);
            if constexpr (ALIGNED) {
                *reinterpret_cast<uint2*>(dz_t + out_off) = pdz;
                *reinterpret_cast<uint2*>(g_t + out_off) = pg;
            } else {
                fp8_e4m3 t1[8], t2[8];
                std::memcpy(t1, &pdz, sizeof(t1));
                std::memcpy(t2, &pg, sizeof(t2));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dz_t[out_off + i] = t1[i];
                    g_t[out_off + i] = t2[i];
                }
            }
        }
        if (sub == 0 && out_r < K_sf_pad) {
            size_t sf_c = mxfp8_sf_off(out_r, mb, n_mb_tiles);
            dz_sf_col[sf_c] = edz;
            g_sf_col[sf_c] = eg;
        }
        __syncthreads();
    }

    int warp_id = tid >> 5;
    int lane = tid & 31;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = db_acc[i];
        v += __shfl_down_sync(0xffffffff, v, 16);
        v += __shfl_down_sync(0xffffffff, v, 8);
        v += __shfl_down_sync(0xffffffff, v, 4);
        if (lane < 4) s_db[warp_id][(sub << 3) + i] = v;
    }
    __syncthreads();
    if (tid < 32 && (k0 + tid) < K) {
        float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
        part_db[static_cast<size_t>(blockIdx.y) * K + k0 + tid] = tot;
    }
}

__global__ void reduce_db_f32_kernel(const float* __restrict__ part_db, float* __restrict__ db_out,
                                     int gm, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K) return;
    float acc = 0.0f;
    for (int m = 0; m < gm; ++m) {
        acc += part_db[static_cast<size_t>(m) * K + col];
    }
    db_out[col] = acc;
}

template <bool ALIGNED>
__global__ void __launch_bounds__(256, 4)
    swiglu_quant_mxfp8_row_cuda_kernel(const bf16* __restrict__ gu, fp8_e4m3* __restrict__ q_row,
                                       uint8_t* __restrict__ sf_row, int M, int M_pad_row,
                                       int M_sf_pad, int D, int Db_pad, int n_db_tiles) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int db = tx >> 2;
    int sub = tx & 3;
    if (db >= Db_pad) return;
    int c = (db << 5) + (sub << 3);
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= M_sf_pad) return;

    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    if (r < M && c < D) {
        size_t base = static_cast<size_t>(r) * (2 * D) + c;
        uint4 raw_g, raw_u;
        if constexpr (ALIGNED) {
            raw_g = *reinterpret_cast<const uint4*>(gu + base);
            raw_u = *reinterpret_cast<const uint4*>(gu + base + D);
        } else {
            bf16 tg[8], tu[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                tg[i] = gu[base + i];
                tu[i] = gu[base + D + i];
            }
            std::memcpy(&raw_g, tg, sizeof(raw_g));
            std::memcpy(&raw_u, tu, sizeof(raw_u));
        }
        const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
        const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&raw_u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __bfloat1622float2(pg[i]);
            float2 fu = __bfloat1622float2(pu[i]);
            float sig0 = 1.0f / (1.0f + expf(-fg.x));
            float sig1 = 1.0f / (1.0f + expf(-fg.y));
            float silu0 = (sig0 == 0.0f) ? 0.0f : fg.x * sig0;
            float silu1 = (sig1 == 0.0f) ? 0.0f : fg.y * sig1;
            float s0 = silu0 * fu.x;
            float s1 = silu1 * fu.y;
            s[2 * i] = s0;
            s[2 * i + 1] = s1;
            amax = max_nan_f32(amax, max_nan_f32(fabsf(s0), fabsf(s1)));
        }
    }
    amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = max_nan_f32(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    uint8_t e;
    float inv_s;
    mxfp8_ue8m0_from_amax(amax, e, inv_s);

    if (r < M_pad_row && c < D) {
        size_t out_off = static_cast<size_t>(r) * D + c;
        uint2 packed = pack_8_fp8(s, inv_s);
        if constexpr (ALIGNED) {
            *reinterpret_cast<uint2*>(q_row + out_off) = packed;
        } else {
            fp8_e4m3 tmp[8];
            std::memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
            for (int i = 0; i < 8; ++i) q_row[out_off + i] = tmp[i];
        }
    }
    if (sub == 0) {
        sf_row[mxfp8_sf_off(r, db, n_db_tiles)] = e;
    }
}

template <bool ALIGNED>
__global__ void __launch_bounds__(128, 4)
    swiglu_bwd_quant_mxfp8_dual_st_cuda_kernel(
        const bf16* __restrict__ ds_in, const bf16* __restrict__ gu_in,
        fp8_e4m3* __restrict__ dgu_q, uint8_t* __restrict__ dgu_sf_row,
        fp8_e4m3* __restrict__ dgu_t, uint8_t* __restrict__ dgu_sf_col,
        fp8_e4m3* __restrict__ s_t, uint8_t* __restrict__ s_sf_col, int M, int M_pad_row,
        int M_pad, int D, int n_kb_tiles_2d, int n_mb_tiles) {
    __shared__ bf16 s_dg[32][34];
    __shared__ bf16 s_du[32][34];
    __shared__ bf16 s_s[32][34];

    int tid = threadIdx.x;  // 0..127
    int r_loc = tid >> 2;   // 0..31
    int sub = tid & 3;      // 0..3 -> 8 elements
    int d0 = blockIdx.x * 32;
    int db = blockIdx.x;
    int m0 = blockIdx.y * 32;
    int mb = blockIdx.y;
    int r = m0 + r_loc;
    int c = d0 + (sub << 3);
    int d_blk_off = D >> 5;
    bool valid = (r < M && c < D);

    uint4 raw_ds = make_uint4(0U, 0U, 0U, 0U);
    uint4 raw_g = make_uint4(0U, 0U, 0U, 0U);
    uint4 raw_u = make_uint4(0U, 0U, 0U, 0U);
    if (valid) {
        size_t ds_off = static_cast<size_t>(r) * D + c;
        size_t gu_off = static_cast<size_t>(r) * (2 * D) + c;
        if constexpr (ALIGNED) {
            raw_ds = *reinterpret_cast<const uint4*>(ds_in + ds_off);
            raw_g = *reinterpret_cast<const uint4*>(gu_in + gu_off);
            raw_u = *reinterpret_cast<const uint4*>(gu_in + gu_off + D);
        } else {
            bf16 tds[8], tg[8], tu[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                tds[i] = ds_in[ds_off + i];
                tg[i] = gu_in[gu_off + i];
                tu[i] = gu_in[gu_off + D + i];
            }
            std::memcpy(&raw_ds, tds, sizeof(raw_ds));
            std::memcpy(&raw_g, tg, sizeof(raw_g));
            std::memcpy(&raw_u, tu, sizeof(raw_u));
        }
    }
    const __nv_bfloat162* pds = reinterpret_cast<const __nv_bfloat162*>(&raw_ds);
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&raw_u);
    float dgv[8], duv[8];
    float am_dg = 0.0f, am_du = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fds = __bfloat1622float2(pds[i]);
        float2 fg = __bfloat1622float2(pg[i]);
        float2 fu = __bfloat1622float2(pu[i]);

        float sig0 = 1.0f / (1.0f + expf(-fg.x));
        float sig1 = 1.0f / (1.0f + expf(-fg.y));
        float silu0 = (sig0 == 0.0f) ? 0.0f : fg.x * sig0;
        float silu1 = (sig1 == 0.0f) ? 0.0f : fg.y * sig1;
        float dsilu0 = sig0 + ((sig0 == 1.0f) ? 0.0f : silu0 * (1.0f - sig0));
        float dsilu1 = sig1 + ((sig1 == 1.0f) ? 0.0f : silu1 * (1.0f - sig1));

        float du0 = valid ? fds.x * silu0 : 0.0f;
        float du1 = valid ? fds.y * silu1 : 0.0f;
        float dg0 = valid ? fds.x * fu.x * dsilu0 : 0.0f;
        float dg1 = valid ? fds.y * fu.y * dsilu1 : 0.0f;
        float sv0 = valid ? silu0 * fu.x : 0.0f;
        float sv1 = valid ? silu1 * fu.y : 0.0f;

        dgv[2 * i] = dg0;
        dgv[2 * i + 1] = dg1;
        duv[2 * i] = du0;
        duv[2 * i + 1] = du1;
        am_dg = max_nan_f32(am_dg, max_nan_f32(fabsf(dg0), fabsf(dg1)));
        am_du = max_nan_f32(am_du, max_nan_f32(fabsf(du0), fabsf(du1)));
        *reinterpret_cast<__nv_bfloat162*>(&s_dg[r_loc][(sub << 3) + 2 * i]) =
            __floats2bfloat162_rn(dg0, dg1);
        *reinterpret_cast<__nv_bfloat162*>(&s_du[r_loc][(sub << 3) + 2 * i]) =
            __floats2bfloat162_rn(du0, du1);
        *reinterpret_cast<__nv_bfloat162*>(&s_s[r_loc][(sub << 3) + 2 * i]) =
            __floats2bfloat162_rn(sv0, sv1);
    }
    am_dg = max_nan_f32(am_dg, __shfl_xor_sync(0xffffffff, am_dg, 2));
    am_dg = max_nan_f32(am_dg, __shfl_xor_sync(0xffffffff, am_dg, 1));
    am_du = max_nan_f32(am_du, __shfl_xor_sync(0xffffffff, am_du, 2));
    am_du = max_nan_f32(am_du, __shfl_xor_sync(0xffffffff, am_du, 1));
    uint8_t edg, edu;
    float idg, idu;
    mxfp8_ue8m0_from_amax(am_dg, edg, idg);
    mxfp8_ue8m0_from_amax(am_du, edu, idu);

    if (r < M_pad_row && c < D) {
        size_t row_off = static_cast<size_t>(r) * (2 * D) + c;
        uint2 pg_p = pack_8_fp8(dgv, idg);
        uint2 pu_p = pack_8_fp8(duv, idu);
        if constexpr (ALIGNED) {
            *reinterpret_cast<uint2*>(dgu_q + row_off) = pg_p;
            *reinterpret_cast<uint2*>(dgu_q + row_off + D) = pu_p;
        } else {
            fp8_e4m3 t1[8], t2[8];
            std::memcpy(t1, &pg_p, sizeof(t1));
            std::memcpy(t2, &pu_p, sizeof(t2));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dgu_q[row_off + i] = t1[i];
                dgu_q[row_off + D + i] = t2[i];
            }
        }
    }
    if (sub == 0 && r < M_pad && db < d_blk_off) {
        dgu_sf_row[mxfp8_sf_off(r, db, n_kb_tiles_2d)] = edg;
        dgu_sf_row[mxfp8_sf_off(r, d_blk_off + db, n_kb_tiles_2d)] = edu;
    }
    __syncthreads();

    int out_r = d0 + r_loc;
    int out_c = m0 + (sub << 3);
    float cdg[8], cdu[8], cs[8];
    float am_cdg = 0.0f, am_cdu = 0.0f, am_cs = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        cdg[i] = __bfloat162float(s_dg[(sub << 3) + i][r_loc]);
        cdu[i] = __bfloat162float(s_du[(sub << 3) + i][r_loc]);
        cs[i] = __bfloat162float(s_s[(sub << 3) + i][r_loc]);
        am_cdg = max_nan_f32(am_cdg, fabsf(cdg[i]));
        am_cdu = max_nan_f32(am_cdu, fabsf(cdu[i]));
        am_cs = max_nan_f32(am_cs, fabsf(cs[i]));
    }
    am_cdg = max_nan_f32(am_cdg, __shfl_xor_sync(0xffffffff, am_cdg, 2));
    am_cdg = max_nan_f32(am_cdg, __shfl_xor_sync(0xffffffff, am_cdg, 1));
    am_cdu = max_nan_f32(am_cdu, __shfl_xor_sync(0xffffffff, am_cdu, 2));
    am_cdu = max_nan_f32(am_cdu, __shfl_xor_sync(0xffffffff, am_cdu, 1));
    am_cs = max_nan_f32(am_cs, __shfl_xor_sync(0xffffffff, am_cs, 2));
    am_cs = max_nan_f32(am_cs, __shfl_xor_sync(0xffffffff, am_cs, 1));
    uint8_t e_cdg, e_cdu, e_cs;
    float i_cdg, i_cdu, i_cs;
    mxfp8_ue8m0_from_amax(am_cdg, e_cdg, i_cdg);
    mxfp8_ue8m0_from_amax(am_cdu, e_cdu, i_cdu);
    mxfp8_ue8m0_from_amax(am_cs, e_cs, i_cs);

    if (out_r < D && out_c < M_pad) {
        size_t g_off = static_cast<size_t>(out_r) * M_pad + out_c;
        size_t u_off = static_cast<size_t>(D + out_r) * M_pad + out_c;
        uint2 pg_c = pack_8_fp8(cdg, i_cdg);
        uint2 pu_c = pack_8_fp8(cdu, i_cdu);
        uint2 ps_c = pack_8_fp8(cs, i_cs);
        if constexpr (ALIGNED) {
            *reinterpret_cast<uint2*>(dgu_t + g_off) = pg_c;
            *reinterpret_cast<uint2*>(dgu_t + u_off) = pu_c;
            *reinterpret_cast<uint2*>(s_t + g_off) = ps_c;
        } else {
            fp8_e4m3 t1[8], t2[8], t3[8];
            std::memcpy(t1, &pg_c, sizeof(t1));
            std::memcpy(t2, &pu_c, sizeof(t2));
            std::memcpy(t3, &ps_c, sizeof(t3));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dgu_t[g_off + i] = t1[i];
                dgu_t[u_off + i] = t2[i];
                s_t[g_off + i] = t3[i];
            }
        }
    }
    if (sub == 0 && out_r < D) {
        size_t sf_g = mxfp8_sf_off(out_r, mb, n_mb_tiles);
        size_t sf_u = mxfp8_sf_off(D + out_r, mb, n_mb_tiles);
        dgu_sf_col[sf_g] = e_cdg;
        dgu_sf_col[sf_u] = e_cdu;
        s_sf_col[sf_g] = e_cs;
    }
}

}  // namespace

extern "C" {

int udit_train_ops_version() { return 2; }

/**
 * Row-major MXFP8 GEMM: D[M, N] = A[M, K] @ B[N, K]^T + beta * D[M, N]
 * A, B: CUDA_R_8F_E4M3; sfA, sfB: 128x4 swizzled VEC32_UE8M0; D: CUDA_R_16BF.
 */
int udit_train_mxfp8_gemm_bf16(const void* A_fp8, const void* sfA, const void* B_fp8,
                               const void* sfB, void* D_bf16, int M, int N, int K, float beta,
                               uintptr_t stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return -2;

    TrainOpsContext* ctx = get_device_context();
    if (!ctx || !ctx->cublas_lt || !ctx->mxfp8_desc || !ctx->lt_workspace) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    // Update scale pointers on pre-initialized descriptor (zero Create/Destroy on hot path).
    if (cublasLtMatmulDescSetAttribute(ctx->mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfB,
                                       sizeof(sfB)) != CUBLAS_STATUS_SUCCESS)
        return -4;
    if (cublasLtMatmulDescSetAttribute(ctx->mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfA,
                                       sizeof(sfA)) != CUBLAS_STATUS_SUCCESS)
        return -4;

    float alpha = 1.0f;
    const int has_beta = (beta != 0.0f) ? 1 : 0;
    LtKey key{N, M, K, has_beta};

    LtEntry* entry = lookup_fast_lt(ctx->device_id, key);
    if (entry == nullptr) {
        std::lock_guard<std::mutex> lock(ctx->mu);
        auto it = ctx->algo_cache.find(key);
        if (it == ctx->algo_cache.end()) {
            auto ne = build_mxfp8_entry(*ctx, N, M, K, alpha, B_fp8, A_fp8, beta, D_bf16, stream);
            it = ctx->algo_cache.emplace(key, std::move(ne)).first;
        }
        entry = it->second.get();
        if (entry && entry->valid) {
            store_fast_lt(ctx->device_id, key, entry);
        }
    }

    if (!entry || !entry->valid) return -5;

    if (beta == 0.0f || entry->beta_supported) {
        cublasStatus_t st =
            cublasLtMatmul(ctx->cublas_lt, ctx->mxfp8_desc, &alpha, B_fp8, entry->layA, A_fp8,
                           entry->layB, &beta, D_bf16, entry->layC, D_bf16, entry->layC,
                           &entry->algo, ctx->lt_workspace, kWorkspaceBytes, stream);
        if (st == CUBLAS_STATUS_SUCCESS) return 0;
        if (beta == 0.0f) return -6;
        entry->beta_supported = false;
    }

    // Safe fallback when a shape doesn't support native beta != 0.0 in cuBLASLt MXFP8.
    size_t n_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
    bf16* tmp = nullptr;
    if (cudaMallocAsync(&tmp, n_elems * sizeof(bf16), stream) != cudaSuccess) return -7;
    float zero = 0.0f;
    cublasStatus_t st =
        cublasLtMatmul(ctx->cublas_lt, ctx->mxfp8_desc, &alpha, B_fp8, entry->layA, A_fp8,
                       entry->layB, &zero, tmp, entry->layC, tmp, entry->layC, &entry->algo,
                       ctx->lt_workspace, kWorkspaceBytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        cudaFreeAsync(tmp, stream);
        return -8;
    }
    size_t blocks = ceil_div((n_elems + 1ULL) >> 1, 256ULL);
    bf16_add_inplace_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        reinterpret_cast<bf16*>(D_bf16), tmp, beta, n_elems);
    cudaError_t err = cudaGetLastError();
    cudaFreeAsync(tmp, stream);
    return (err == cudaSuccess) ? 0 : -9;
}

int udit_train_quant_mxfp8_row(const void* x_bf16, void* q_row, void* sf_row, int M, int M_pad_row,
                               int M_sf_pad, int K, uintptr_t stream_ptr) {
    if (M_sf_pad <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* x = reinterpret_cast<const bf16*>(x_bf16);
    auto* q = reinterpret_cast<fp8_e4m3*>(q_row);
    auto* sf = reinterpret_cast<uint8_t*>(sf_row);
    int kb_pad = (((K >> 5) + 3) >> 2) << 2;
    int n_kb_tiles = kb_pad >> 2;
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(kb_pad) * 4ULL, 32ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(M_sf_pad), 8ULL)));
    bool aligned = is_aligned(x, 16) && is_aligned(q, 8);
    if (aligned) {
        quant_mxfp8_row_cuda_kernel<true>
            <<<grid, block, 0, stream>>>(x, q, sf, M, M_pad_row, M_sf_pad, K, kb_pad, n_kb_tiles);
    } else {
        quant_mxfp8_row_cuda_kernel<false>
            <<<grid, block, 0, stream>>>(x, q, sf, M, M_pad_row, M_sf_pad, K, kb_pad, n_kb_tiles);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int udit_train_quant_mxfp8_dual(const void* x_bf16, void* q_row, void* sf_row, void* q_t,
                                void* sf_col, int M, int M_pad_row, int M_pad, int K, int K_sf_pad,
                                uintptr_t stream_ptr) {
    if (M_pad <= 0 || K <= 0) return 0;
    if ((K & 31) != 0 || (M_pad & 127) != 0 || (K_sf_pad & 127) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* x = reinterpret_cast<const bf16*>(x_bf16);
    auto* qr = reinterpret_cast<fp8_e4m3*>(q_row);
    auto* sfr = reinterpret_cast<uint8_t*>(sf_row);
    auto* qt = reinterpret_cast<fp8_e4m3*>(q_t);
    auto* sfc = reinterpret_cast<uint8_t*>(sf_col);
    int kb_pad = (((K >> 5) + 3) >> 2) << 2;
    int n_kb_tiles = kb_pad >> 2;
    int n_mb_tiles = M_pad >> 7;
    dim3 grid(static_cast<unsigned>(K_sf_pad >> 5), static_cast<unsigned>(M_pad >> 5));
    bool aligned = is_aligned(x, 16) && is_aligned(qr, 8) && is_aligned(qt, 8);
    if (aligned) {
        quant_mxfp8_dual_32x32_kernel<true><<<grid, 128, 0, stream>>>(
            x, qr, sfr, qt, sfc, M, M_pad_row, M_pad, K, K_sf_pad, kb_pad, n_kb_tiles, n_mb_tiles);
    } else {
        quant_mxfp8_dual_32x32_kernel<false><<<grid, 128, 0, stream>>>(
            x, qr, sfr, qt, sfc, M, M_pad_row, M_pad, K, K_sf_pad, kb_pad, n_kb_tiles, n_mb_tiles);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int udit_train_bias_gelu_quant_mxfp8_row(const void* x_bf16, const void* b_bf16, void* q_row,
                                         void* sf_row, int M, int M_pad_row, int M_sf_pad, int K,
                                         uintptr_t stream_ptr) {
    if (M_sf_pad <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* x = reinterpret_cast<const bf16*>(x_bf16);
    const auto* b = reinterpret_cast<const bf16*>(b_bf16);
    auto* q = reinterpret_cast<fp8_e4m3*>(q_row);
    auto* sf = reinterpret_cast<uint8_t*>(sf_row);
    int kb_pad = (((K >> 5) + 3) >> 2) << 2;
    int n_kb_tiles = kb_pad >> 2;
    dim3 block(32, 4);
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(kb_pad) * 4ULL, 32ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(M_sf_pad), 32ULL)));
    bool aligned = is_aligned(x, 16) && is_aligned(b, 16) && is_aligned(q, 8);
    if (aligned) {
        bias_gelu_quant_mxfp8_row_cuda_kernel<true><<<grid, block, 0, stream>>>(
            x, b, q, sf, M, M_pad_row, M_sf_pad, K, kb_pad, n_kb_tiles);
    } else {
        bias_gelu_quant_mxfp8_row_cuda_kernel<false><<<grid, block, 0, stream>>>(
            x, b, q, sf, M, M_pad_row, M_sf_pad, K, kb_pad, n_kb_tiles);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int udit_train_gelu_bwd_quant_mxfp8_dual_and_gt(const void* dg_bf16, const void* x_bf16,
                                                const void* b_bf16, void* dz_q, void* dz_sf_row,
                                                void* dz_t, void* dz_sf_col, void* g_t,
                                                void* g_sf_col, void* db_out_f32, int M,
                                                int M_pad_row, int M_pad, int K, int K_sf_pad,
                                                uintptr_t stream_ptr) {
    if (M_pad <= 0 || K <= 0) return 0;
    if ((K & 31) != 0 || (M_pad & 127) != 0 || (K_sf_pad & 127) != 0) return -2;
    TrainOpsContext* ctx = get_device_context();
    if (!ctx) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int gm = static_cast<int>(ceil_div(static_cast<size_t>(M_pad), 256ULL));
    float* part_db = nullptr;
    {
        std::lock_guard<std::mutex> lock(ctx->mu);
        part_db = ctx->ensure_db_scratch(static_cast<size_t>(gm) * static_cast<size_t>(K));
    }
    if (!part_db) return -3;

    const auto* dg = reinterpret_cast<const bf16*>(dg_bf16);
    const auto* x = reinterpret_cast<const bf16*>(x_bf16);
    const auto* b = reinterpret_cast<const bf16*>(b_bf16);
    auto* dzq = reinterpret_cast<fp8_e4m3*>(dz_q);
    auto* dzsfr = reinterpret_cast<uint8_t*>(dz_sf_row);
    auto* dzt = reinterpret_cast<fp8_e4m3*>(dz_t);
    auto* dzsfc = reinterpret_cast<uint8_t*>(dz_sf_col);
    auto* gt = reinterpret_cast<fp8_e4m3*>(g_t);
    auto* gsfc = reinterpret_cast<uint8_t*>(g_sf_col);
    auto* db_f32 = reinterpret_cast<float*>(db_out_f32);

    int kb_pad = (((K >> 5) + 3) >> 2) << 2;
    int n_kb_tiles = kb_pad >> 2;
    int n_mb_tiles = M_pad >> 7;
    dim3 grid(static_cast<unsigned>(K_sf_pad >> 5), static_cast<unsigned>(gm));
    bool aligned = is_aligned(dg, 16) && is_aligned(x, 16) && is_aligned(dzq, 8) &&
                   is_aligned(dzt, 8) && is_aligned(gt, 8);
    if (aligned) {
        gelu_bwd_quant_mxfp8_dual_gt_cuda_kernel<true><<<grid, 128, 0, stream>>>(
            dg, x, b, dzq, dzsfr, dzt, dzsfc, gt, gsfc, part_db, M, M_pad_row, M_pad, K, K_sf_pad,
            kb_pad, n_kb_tiles, n_mb_tiles);
    } else {
        gelu_bwd_quant_mxfp8_dual_gt_cuda_kernel<false><<<grid, 128, 0, stream>>>(
            dg, x, b, dzq, dzsfr, dzt, dzsfc, gt, gsfc, part_db, M, M_pad_row, M_pad, K, K_sf_pad,
            kb_pad, n_kb_tiles, n_mb_tiles);
    }
    if (cudaGetLastError() != cudaSuccess) return -4;

    unsigned red_blk = static_cast<unsigned>(ceil_div(static_cast<size_t>(K), 128ULL));
    reduce_db_f32_kernel<<<red_blk, 128, 0, stream>>>(part_db, db_f32, gm, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -5;
}

int udit_train_swiglu_quant_mxfp8_row(const void* gu_bf16, void* q_row, void* sf_row, int M,
                                      int M_pad_row, int M_sf_pad, int D, uintptr_t stream_ptr) {
    if (M_sf_pad <= 0 || D <= 0) return 0;
    if ((D & 31) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* gu = reinterpret_cast<const bf16*>(gu_bf16);
    auto* q = reinterpret_cast<fp8_e4m3*>(q_row);
    auto* sf = reinterpret_cast<uint8_t*>(sf_row);
    int db_pad = (((D >> 5) + 3) >> 2) << 2;
    int n_db_tiles = db_pad >> 2;
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(db_pad) * 4ULL, 32ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(M_sf_pad), 8ULL)));
    bool aligned = is_aligned(gu, 16) && is_aligned(q, 8);
    if (aligned) {
        swiglu_quant_mxfp8_row_cuda_kernel<true>
            <<<grid, block, 0, stream>>>(gu, q, sf, M, M_pad_row, M_sf_pad, D, db_pad, n_db_tiles);
    } else {
        swiglu_quant_mxfp8_row_cuda_kernel<false>
            <<<grid, block, 0, stream>>>(gu, q, sf, M, M_pad_row, M_sf_pad, D, db_pad, n_db_tiles);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int udit_train_swiglu_bwd_quant_mxfp8_dual_and_st(const void* ds_bf16, const void* gu_bf16,
                                                  void* dgu_q, void* dgu_sf_row, void* dgu_t,
                                                  void* dgu_sf_col, void* s_t, void* s_sf_col,
                                                  int M, int M_pad_row, int M_pad, int D,
                                                  uintptr_t stream_ptr) {
    if (M_pad <= 0 || D <= 0) return 0;
    if ((D & 127) != 0 || (M_pad & 127) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* ds = reinterpret_cast<const bf16*>(ds_bf16);
    const auto* gu = reinterpret_cast<const bf16*>(gu_bf16);
    auto* dguq = reinterpret_cast<fp8_e4m3*>(dgu_q);
    auto* dgusfr = reinterpret_cast<uint8_t*>(dgu_sf_row);
    auto* dgut = reinterpret_cast<fp8_e4m3*>(dgu_t);
    auto* dgusfc = reinterpret_cast<uint8_t*>(dgu_sf_col);
    auto* st = reinterpret_cast<fp8_e4m3*>(s_t);
    auto* ssfc = reinterpret_cast<uint8_t*>(s_sf_col);

    int n_kb_tiles_2d = (2 * D) >> 7;
    int n_mb_tiles = M_pad >> 7;
    dim3 grid(static_cast<unsigned>(D >> 5), static_cast<unsigned>(M_pad >> 5));
    bool aligned = is_aligned(ds, 16) && is_aligned(gu, 16) && is_aligned(dguq, 8) &&
                   is_aligned(dgut, 8) && is_aligned(st, 8);
    if (aligned) {
        swiglu_bwd_quant_mxfp8_dual_st_cuda_kernel<true><<<grid, 128, 0, stream>>>(
            ds, gu, dguq, dgusfr, dgut, dgusfc, st, ssfc, M, M_pad_row, M_pad, D, n_kb_tiles_2d,
            n_mb_tiles);
    } else {
        swiglu_bwd_quant_mxfp8_dual_st_cuda_kernel<false><<<grid, 128, 0, stream>>>(
            ds, gu, dguq, dgusfr, dgut, dgusfc, st, ssfc, M, M_pad_row, M_pad, D, n_kb_tiles_2d,
            n_mb_tiles);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int udit_train_dwconv7x7_nhwc_fwd(const void* x_bf16, const void* w_bf16, void* y_bf16, int B,
                                  int H, int W, int C, uintptr_t stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* x = reinterpret_cast<const bf16*>(x_bf16);
    const auto* w = reinterpret_cast<const bf16*>(w_bf16);
    auto* y = reinterpret_cast<bf16*>(y_bf16);

    int tiles_h = (H + 7) >> 3;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * tiles_h, 65535));
    if (((C & 31) == 0) && is_aligned(x, 16) && is_aligned(y, 4)) {
        dim3 grid(static_cast<unsigned>(C >> 5), static_cast<unsigned>((W + 15) >> 4), gz);
        dwconv7x7_nhwc_t8x16_c32_kernel<false, false>
            <<<grid, dim3(32, 8), 0, stream>>>(x, w, y, nullptr, B, H, W, C);
    } else {
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 32ULL)),
                  static_cast<unsigned>((W + 7) >> 3), gz);
        if (((C & 7) == 0) && is_aligned(x, 16)) {
            dwconv7x7_nhwc_tiled_kernel<false, true, false>
                <<<grid, dim3(32, 8), 0, stream>>>(x, w, y, nullptr, B, H, W, C);
        } else {
            dwconv7x7_nhwc_tiled_kernel<false, false, false>
                <<<grid, dim3(32, 8), 0, stream>>>(x, w, y, nullptr, B, H, W, C);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int udit_train_dwconv7x7_nhwc_bwd(const void* dy_bf16, const void* x_bf16, const void* w_bf16,
                                  void* dx_bf16, void* dw_bf16, const void* dx_add_opt_bf16, int B,
                                  int H, int W, int C, int accum_dw, uintptr_t stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* dy = reinterpret_cast<const bf16*>(dy_bf16);
    const auto* x = reinterpret_cast<const bf16*>(x_bf16);
    const auto* w = reinterpret_cast<const bf16*>(w_bf16);
    auto* dx = reinterpret_cast<bf16*>(dx_bf16);
    auto* dw = reinterpret_cast<bf16*>(dw_bf16);
    const auto* dx_add = reinterpret_cast<const bf16*>(dx_add_opt_bf16);

    int tiles_h = (H + 7) >> 3;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * tiles_h, 65535));

    if (dx != nullptr) {
        bool fast_c32 = ((C & 31) == 0) && is_aligned(dy, 16) && is_aligned(dx, 4) &&
                        (dx_add == nullptr || is_aligned(dx_add, 4));
        if (fast_c32) {
            dim3 grid(static_cast<unsigned>(C >> 5), static_cast<unsigned>((W + 15) >> 4), gz);
            if (dx_add != nullptr) {
                dwconv7x7_nhwc_t8x16_c32_kernel<true, true>
                    <<<grid, dim3(32, 8), 0, stream>>>(dy, w, dx, dx_add, B, H, W, C);
            } else {
                dwconv7x7_nhwc_t8x16_c32_kernel<true, false>
                    <<<grid, dim3(32, 8), 0, stream>>>(dy, w, dx, nullptr, B, H, W, C);
            }
        } else {
            dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 32ULL)),
                      static_cast<unsigned>((W + 7) >> 3), gz);
            bool vec8 = ((C & 7) == 0) && is_aligned(dy, 16);
            if (dx_add != nullptr) {
                if (vec8) {
                    dwconv7x7_nhwc_tiled_kernel<true, true, true>
                        <<<grid, dim3(32, 8), 0, stream>>>(dy, w, dx, dx_add, B, H, W, C);
                } else {
                    dwconv7x7_nhwc_tiled_kernel<true, false, true>
                        <<<grid, dim3(32, 8), 0, stream>>>(dy, w, dx, dx_add, B, H, W, C);
                }
            } else {
                if (vec8) {
                    dwconv7x7_nhwc_tiled_kernel<true, true, false>
                        <<<grid, dim3(32, 8), 0, stream>>>(dy, w, dx, nullptr, B, H, W, C);
                } else {
                    dwconv7x7_nhwc_tiled_kernel<true, false, false>
                        <<<grid, dim3(32, 8), 0, stream>>>(dy, w, dx, nullptr, B, H, W, C);
                }
            }
        }
        if (cudaGetLastError() != cudaSuccess) return -2;
    }

    if (dw != nullptr) {
        TrainOpsContext* ctx = get_device_context();
        if (!ctx) return -3;
        size_t scratch_elems = static_cast<size_t>(49) * static_cast<size_t>(C);
        float* scratch = nullptr;
        {
            std::lock_guard<std::mutex> lock(ctx->mu);
            scratch = ctx->ensure_dw_scratch(scratch_elems);
        }
        if (!scratch) return -4;
        if (cudaMemsetAsync(scratch, 0, scratch_elems * sizeof(float), stream) != cudaSuccess)
            return -5;

        dim3 grid_w(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 32ULL)),
                    static_cast<unsigned>((W + 7) >> 3), gz);
        bool vec8 = ((C & 7) == 0) && is_aligned(x, 16) && is_aligned(dy, 16);
        if (vec8) {
            dwconv7x7_nhwc_bwd_weight_tiled_kernel<true>
                <<<grid_w, dim3(32, 7), 0, stream>>>(dy, x, scratch, B, H, W, C);
        } else {
            dwconv7x7_nhwc_bwd_weight_tiled_kernel<false>
                <<<grid_w, dim3(32, 7), 0, stream>>>(dy, x, scratch, B, H, W, C);
        }
        if (cudaGetLastError() != cudaSuccess) return -6;

        unsigned blk_store = static_cast<unsigned>(ceil_div(scratch_elems, 256ULL));
        if (accum_dw != 0) {
            dwconv7x7_store_f32_to_bf16_kernel<true>
                <<<blk_store, 256, 0, stream>>>(scratch, dw, C);
        } else {
            dwconv7x7_store_f32_to_bf16_kernel<false>
                <<<blk_store, 256, 0, stream>>>(scratch, dw, C);
        }
        if (cudaGetLastError() != cudaSuccess) return -7;
    }

    return 0;
}

}  // extern "C"
