#pragma once

/**
 * @file udit_common.cuh
 * @brief Common CUDA 13.4 / Blackwell sm_120f runtime utilities, error checking,
 *        device context with cuBLASLt algo cache, inference MXFP8 weight cache,
 *        stream-ordered memory pool, and fast BF16/FP8/UE8M0 conversion primitives.
 */

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <curand.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace udit {

using bf16 = __nv_bfloat16;
using fp8_e4m3 = __nv_fp8_e4m3;
using fp8_e5m2 = __nv_fp8_e5m2;

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error at ") + file + ":" + std::to_string(line) +
                                 " (" + expr + "): " + cudaGetErrorString(err));
    }
}

inline void cublas_check(cublasStatus_t status, const char* expr, const char* file, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS error at ") + file + ":" +
                                 std::to_string(line) + " (" + expr +
                                 "): code=" + std::to_string(static_cast<int>(status)));
    }
}

inline void curand_check(curandStatus_t status, const char* expr, const char* file, int line) {
    if (status != CURAND_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuRAND error at ") + file + ":" +
                                 std::to_string(line) + " (" + expr +
                                 "): code=" + std::to_string(static_cast<int>(status)));
    }
}

#define UDIT_CUDA_CHECK(expr) ::udit::cuda_check((expr), #expr, __FILE__, __LINE__)
#define UDIT_CUBLAS_CHECK(expr) ::udit::cublas_check((expr), #expr, __FILE__, __LINE__)
#define UDIT_CURAND_CHECK(expr) ::udit::curand_check((expr), #expr, __FILE__, __LINE__)

constexpr size_t ceil_div(size_t a, size_t b) { return (a + b - 1) / b; }

__host__ __device__ inline float bf16_to_f32(bf16 x) { return __bfloat162float(x); }
__host__ __device__ inline bf16 f32_to_bf16(float x) { return __float2bfloat16(x); }

/**
 * @brief Branch-minimal IEEE-754 exponent extraction for OCP UE8M0 power-of-two scale
 *        ceil(log2(amax / 448.0f)) + 127. Avoids transcendental log2f/ceilf in hot kernels.
 */
__host__ __device__ inline uint8_t encode_ue8m0_from_amax(float amax) {
    if (!(amax > 1e-30f)) {
        return 127;
    }
    if (!isfinite(amax)) {
        return 254;
    }
    float desired = amax * (1.0f / 448.0f);
    uint32_t bits = 0;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(desired);
#else
    std::memcpy(&bits, &desired, sizeof(bits));
#endif
    int biased = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__host__ __device__ inline float decode_ue8m0(uint8_t e) {
    if (e == 0) return ldexpf(1.0f, -127);
    if (e == 255) return 1.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

/**
 * @brief Fast reciprocal of decode_ue8m0(e) = 2^(127 - e) without FP32 division or ldexpf.
 */
__host__ __device__ inline float decode_ue8m0_inv(uint8_t e) {
    if (e >= 1 && e <= 253) {
        uint32_t inv_bits = static_cast<uint32_t>(254 - e) << 23;
#ifdef __CUDA_ARCH__
        return __uint_as_float(inv_bits);
#else
        float out = 0.0f;
        std::memcpy(&out, &inv_bits, sizeof(out));
        return out;
#endif
    }
    if (e == 254) {
        uint32_t sub = 0x00400000u;  // 2^-127
#ifdef __CUDA_ARCH__
        return __uint_as_float(sub);
#else
        float out = 0.0f;
        std::memcpy(&out, &sub, sizeof(out));
        return out;
#endif
    }
    if (e == 0) {
        uint32_t hi = 0x7F000000u;  // 2^127
#ifdef __CUDA_ARCH__
        return __uint_as_float(hi);
#else
        float out = 0.0f;
        std::memcpy(&out, &hi, sizeof(out));
        return out;
#endif
    }
    return 1.0f;
}

/**
 * @brief cuBLASLt 128x4 swizzled block-scale offset for VEC32_UE8M0 MXFP8 tensors.
 */
__host__ __device__ inline size_t mxfp8_sf_swizzle_offset(int outer, int inner, int num_tile_cols) {
    int tile_row = outer >> 7;
    int tile_col = inner >> 2;
    int local_outer = outer & 127;
    int local_inner = inner & 3;
    int intra = ((local_outer & 31) << 4) | ((local_outer >> 5) << 2) | local_inner;
    return (static_cast<size_t>(tile_row) * static_cast<size_t>(num_tile_cols) +
            static_cast<size_t>(tile_col)) *
               512ULL +
           static_cast<size_t>(intra);
}

/**
 * @brief Exact byte size required for a 128x4 swizzled VEC32_UE8M0 MXFP8 scale-factor buffer.
 */
constexpr size_t mxfp8_sf_swizzle_bytes(int rows, int K) {
    return ceil_div(static_cast<size_t>(rows), 128ULL) *
           ceil_div(static_cast<size_t>(K >> 5), 4ULL) * 512ULL;
}

/** @brief Key for caching resolved cuBLASLt heuristics across identical GEMM shapes. */
struct LtAlgoCacheKey {
    int kind;  // 0=BF16, 1=FP8, 2=MXFP8
    int typeA;
    int typeB;
    int opA;
    int opB;
    int m;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    int ldd;
    int batch_count;
    int has_bias;
    int has_beta;

    bool operator==(const LtAlgoCacheKey& o) const {
        return kind == o.kind && typeA == o.typeA && typeB == o.typeB && opA == o.opA &&
               opB == o.opB && m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb &&
               ldc == o.ldc && ldd == o.ldd && batch_count == o.batch_count &&
               has_bias == o.has_bias && has_beta == o.has_beta;
    }
};

struct LtAlgoCacheKeyHash {
    size_t operator()(const LtAlgoCacheKey& k) const {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](int v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.kind);
        mix(k.typeA);
        mix(k.typeB);
        mix(k.opA);
        mix(k.opB);
        mix(k.m);
        mix(k.n);
        mix(k.k);
        mix(k.lda);
        mix(k.ldb);
        mix(k.ldc);
        mix(k.ldd);
        mix(k.batch_count);
        mix(k.has_bias);
        mix(k.has_beta);
        return h;
    }
};

struct LtAlgoCacheEntry {
    bool valid = false;
    bool beta_supported = true;
    cublasLtMatmulAlgo_t algo{};
};

/** @brief Cached pre-quantized MXFP8 weight matrix + 128x4 swizzled UE8M0 scale factors. */
struct Mxfp8CachedWeight {
    uint8_t* w_fp8 = nullptr;
    uint8_t* sf_w = nullptr;
    int N = 0;
    int K = 0;
};

/** @brief Cached pre-quantized dynamic per-tensor FP8 E4M3 weight matrix + scalar scale. */
struct Fp8CachedWeight {
    uint8_t* w_fp8 = nullptr;
    float* scale_w = nullptr;
    int N = 0;
    int K = 0;
};

/**
 * @brief Shared GPU execution context holding CUDA stream, cuBLASLt/cuBLAS handles,
 *        cuBLASLt heuristic cache, inference FP8/MXFP8 weight caches, and persistent workspaces.
 */
struct CudaContext {
    int device_id = 0;
    cudaDeviceProp props{};
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasHandle_t cublas = nullptr;
    curandGenerator_t curand_gen = nullptr;

    void* lt_workspace = nullptr;
    size_t lt_workspace_bytes = 32ULL * 1024ULL * 1024ULL;

    // Cached cuBLASLt algorithms keyed by GEMM signature (eliminates ~3800 CPU lookups/step)
    std::unordered_map<LtAlgoCacheKey, LtAlgoCacheEntry, LtAlgoCacheKeyHash> lt_algo_cache;

    // Optional frozen-weight FP8/MXFP8 caches for inference (per-call gated so Stage 4 models do not clash)
    bool enable_weight_cache = false;
    std::unordered_map<const bf16*, Mxfp8CachedWeight> mxfp8_weight_cache;
    std::unordered_map<const bf16*, Fp8CachedWeight> fp8_weight_cache;

    // Monotonic epoch incremented on scratch reallocation or weight-cache eviction (CUDA Graph key)
    uint64_t alloc_epoch = 0;

    // Reusable FP8 / MXFP8 quantization + transpose scratch buffers (stream-ordered, grown lazily)
    uint8_t* fp8_buf_a = nullptr;
    size_t fp8_buf_a_bytes = 0;
    uint8_t* fp8_buf_b = nullptr;
    size_t fp8_buf_b_bytes = 0;
    uint8_t* sf_buf_a = nullptr;
    size_t sf_buf_a_bytes = 0;
    uint8_t* sf_buf_b = nullptr;
    size_t sf_buf_b_bytes = 0;
    // [0..1]: FP8 weight/bwd amax/scale, [8]: grad_norm_sq, [9]: grad_scale_dev,
    // [10..15]: async scalar loss slots, [18..81]: batched muon norms (up to 64 slices),
    // [96..99]: FP8 ping-pong fwd amax (96,97) & scale (98,99)
    float* scalar_scales = nullptr;
    float* h_pinned_scalars = nullptr;
    int fp8_amax_toggle = 0;

    // Reusable Muon NS-5 workspace (batched slices)
    bf16* muon_scratch = nullptr;
    size_t muon_scratch_elems = 0;

    // Reusable device pointer-table scratch for multi-tensor EMA / grad-norm / batched Muon
    void* multitensor_scratch = nullptr;
    size_t multitensor_scratch_bytes = 0;

    // Reusable FP32 scratch for norm/AdaLN/FlashAttn backward reductions (eliminates per-call malloc)
    float* norm_bwd_scratch = nullptr;
    size_t norm_bwd_scratch_elems = 0;

    // Reusable 3D-mRoPE cos/sin & L_valid cache (computed once per forward, reused across all DiT blocks)
    float* rope_cos_sin_buf = nullptr;
    size_t rope_cos_sin_elems = 0;
    int* l_valid_buf = nullptr;
    size_t l_valid_elems = 0;

    explicit CudaContext(int dev = 0, size_t lt_ws_bytes = 32ULL * 1024ULL * 1024ULL)
        : device_id(dev), lt_workspace_bytes(lt_ws_bytes) {
        try {
            UDIT_CUDA_CHECK(cudaSetDevice(device_id));
            UDIT_CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));

            // Keep stream-ordered memory pool warm across backward/recompute transients without OS page thrash
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool != nullptr) {
                uint64_t threshold = 512ULL * 1024ULL * 1024ULL;
                cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
            }

            UDIT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            UDIT_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
            UDIT_CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
            UDIT_CUBLAS_CHECK(cublasCreate(&cublas));
            UDIT_CUBLAS_CHECK(cublasSetStream(cublas, stream));
            UDIT_CURAND_CHECK(curandCreateGenerator(&curand_gen, CURAND_RNG_PSEUDO_DEFAULT));
            UDIT_CURAND_CHECK(curandSetStream(curand_gen, stream));
            UDIT_CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(curand_gen, 1337ULL));
            UDIT_CUDA_CHECK(cudaMalloc(&lt_workspace, lt_workspace_bytes));
            UDIT_CUDA_CHECK(cudaMalloc(&scalar_scales, 128 * sizeof(float)));
            UDIT_CUDA_CHECK(cudaMemset(scalar_scales, 0, 128 * sizeof(float)));
            UDIT_CUDA_CHECK(
                cudaHostAlloc(&h_pinned_scalars, 32 * sizeof(float), cudaHostAllocDefault));
        } catch (...) {
            release_resources();
            throw;
        }
    }

    ~CudaContext() { release_resources(); }

    void release_resources() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        clear_weight_cache();
        if (l_valid_buf) {
            cudaFreeAsync(l_valid_buf, stream);
            l_valid_buf = nullptr;
            l_valid_elems = 0;
        }
        if (rope_cos_sin_buf) {
            cudaFreeAsync(rope_cos_sin_buf, stream);
            rope_cos_sin_buf = nullptr;
            rope_cos_sin_elems = 0;
        }
        if (norm_bwd_scratch) {
            cudaFreeAsync(norm_bwd_scratch, stream);
            norm_bwd_scratch = nullptr;
            norm_bwd_scratch_elems = 0;
        }
        if (multitensor_scratch) {
            cudaFreeAsync(multitensor_scratch, stream);
            multitensor_scratch = nullptr;
            multitensor_scratch_bytes = 0;
        }
        if (muon_scratch) {
            cudaFreeAsync(muon_scratch, stream);
            muon_scratch = nullptr;
            muon_scratch_elems = 0;
        }
        if (h_pinned_scalars) {
            cudaFreeHost(h_pinned_scalars);
            h_pinned_scalars = nullptr;
        }
        if (scalar_scales) {
            cudaFree(scalar_scales);
            scalar_scales = nullptr;
        }
        if (sf_buf_b) {
            cudaFreeAsync(sf_buf_b, stream);
            sf_buf_b = nullptr;
            sf_buf_b_bytes = 0;
        }
        if (sf_buf_a) {
            cudaFreeAsync(sf_buf_a, stream);
            sf_buf_a = nullptr;
            sf_buf_a_bytes = 0;
        }
        if (fp8_buf_b) {
            cudaFreeAsync(fp8_buf_b, stream);
            fp8_buf_b = nullptr;
            fp8_buf_b_bytes = 0;
        }
        if (fp8_buf_a) {
            cudaFreeAsync(fp8_buf_a, stream);
            fp8_buf_a = nullptr;
            fp8_buf_a_bytes = 0;
        }
        if (lt_workspace) {
            cudaFree(lt_workspace);
            lt_workspace = nullptr;
        }
        if (stream) cudaStreamSynchronize(stream);
        if (curand_gen) {
            curandDestroyGenerator(curand_gen);
            curand_gen = nullptr;
        }
        if (cublas) {
            cublasDestroy(cublas);
            cublas = nullptr;
        }
        if (cublas_lt) {
            cublasLtDestroy(cublas_lt);
            cublas_lt = nullptr;
        }
        if (copy_stream) {
            cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;

    void evict_weight_ptr(const bf16* w_ptr) {
        auto it_m = mxfp8_weight_cache.find(w_ptr);
        if (it_m != mxfp8_weight_cache.end()) {
            if (it_m->second.w_fp8) cudaFreeAsync(it_m->second.w_fp8, stream);
            if (it_m->second.sf_w) cudaFreeAsync(it_m->second.sf_w, stream);
            mxfp8_weight_cache.erase(it_m);
            ++alloc_epoch;
        }
        auto it_f = fp8_weight_cache.find(w_ptr);
        if (it_f != fp8_weight_cache.end()) {
            if (it_f->second.w_fp8) cudaFreeAsync(it_f->second.w_fp8, stream);
            if (it_f->second.scale_w) cudaFreeAsync(it_f->second.scale_w, stream);
            fp8_weight_cache.erase(it_f);
            ++alloc_epoch;
        }
    }

    void clear_weight_cache() {
        if (!mxfp8_weight_cache.empty() || !fp8_weight_cache.empty()) {
            ++alloc_epoch;
        }
        for (auto& kv : mxfp8_weight_cache) {
            if (kv.second.w_fp8) cudaFreeAsync(kv.second.w_fp8, stream);
            if (kv.second.sf_w) cudaFreeAsync(kv.second.sf_w, stream);
        }
        mxfp8_weight_cache.clear();
        for (auto& kv : fp8_weight_cache) {
            if (kv.second.w_fp8) cudaFreeAsync(kv.second.w_fp8, stream);
            if (kv.second.scale_w) cudaFreeAsync(kv.second.scale_w, stream);
        }
        fp8_weight_cache.clear();
    }

    void ensure_fp8_scratch(size_t bytes_a, size_t bytes_b, size_t sf_a = 0, size_t sf_b = 0) {
        auto grow = [&](uint8_t*& ptr, size_t& cap, size_t req) {
            if (req > cap) {
                if (ptr) {
                    cudaFreeAsync(ptr, stream);
                    ptr = nullptr;
                    cap = 0;
                    ++alloc_epoch;
                }
                size_t alloc_bytes = ((req + 255ULL) / 256ULL) * 256ULL;
                UDIT_CUDA_CHECK(cudaMallocAsync(&ptr, alloc_bytes, stream));
                cap = alloc_bytes;
                ++alloc_epoch;
            }
        };
        grow(fp8_buf_a, fp8_buf_a_bytes, bytes_a);
        grow(fp8_buf_b, fp8_buf_b_bytes, bytes_b);
        if (sf_a > 0) grow(sf_buf_a, sf_buf_a_bytes, sf_a);
        if (sf_b > 0) grow(sf_buf_b, sf_buf_b_bytes, sf_b);
    }

    void ensure_muon_scratch(size_t req_elems) {
        if (req_elems > muon_scratch_elems) {
            if (muon_scratch) {
                cudaFreeAsync(muon_scratch, stream);
                muon_scratch = nullptr;
                muon_scratch_elems = 0;
                ++alloc_epoch;
            }
            UDIT_CUDA_CHECK(cudaMallocAsync(&muon_scratch, req_elems * sizeof(bf16), stream));
            muon_scratch_elems = req_elems;
            ++alloc_epoch;
        }
    }

    void* ensure_multitensor_scratch(size_t req_bytes) {
        if (req_bytes > multitensor_scratch_bytes) {
            if (multitensor_scratch) {
                cudaFreeAsync(multitensor_scratch, stream);
                multitensor_scratch = nullptr;
                multitensor_scratch_bytes = 0;
                ++alloc_epoch;
            }
            size_t alloc_bytes = ((req_bytes + 255ULL) / 256ULL) * 256ULL;
            UDIT_CUDA_CHECK(cudaMallocAsync(&multitensor_scratch, alloc_bytes, stream));
            multitensor_scratch_bytes = alloc_bytes;
            ++alloc_epoch;
        }
        return multitensor_scratch;
    }

    float* ensure_norm_bwd_scratch(size_t req_elems) {
        if (req_elems > norm_bwd_scratch_elems) {
            if (norm_bwd_scratch) {
                cudaFreeAsync(norm_bwd_scratch, stream);
                norm_bwd_scratch = nullptr;
                norm_bwd_scratch_elems = 0;
                ++alloc_epoch;
            }
            size_t alloc_elems = ((req_elems + 255ULL) / 256ULL) * 256ULL;
            UDIT_CUDA_CHECK(cudaMallocAsync(&norm_bwd_scratch, alloc_elems * sizeof(float), stream));
            norm_bwd_scratch_elems = alloc_elems;
            ++alloc_epoch;
        }
        return norm_bwd_scratch;
    }

    float* ensure_rope_cos_sin(size_t req_elems) {
        if (req_elems > rope_cos_sin_elems) {
            if (rope_cos_sin_buf) {
                cudaFreeAsync(rope_cos_sin_buf, stream);
                rope_cos_sin_buf = nullptr;
                rope_cos_sin_elems = 0;
                ++alloc_epoch;
            }
            size_t alloc_elems = ((req_elems + 255ULL) / 256ULL) * 256ULL;
            UDIT_CUDA_CHECK(
                cudaMallocAsync(&rope_cos_sin_buf, alloc_elems * sizeof(float), stream));
            rope_cos_sin_elems = alloc_elems;
            ++alloc_epoch;
        }
        return rope_cos_sin_buf;
    }

    int* ensure_l_valid(size_t req_elems) {
        if (req_elems > l_valid_elems) {
            if (l_valid_buf) {
                cudaFreeAsync(l_valid_buf, stream);
                l_valid_buf = nullptr;
                l_valid_elems = 0;
                ++alloc_epoch;
            }
            size_t alloc_elems = ((req_elems + 63ULL) / 64ULL) * 64ULL;
            UDIT_CUDA_CHECK(cudaMallocAsync(&l_valid_buf, alloc_elems * sizeof(int), stream));
            l_valid_elems = alloc_elems;
            ++alloc_epoch;
        }
        return l_valid_buf;
    }

    float* grad_norm_sq_ptr() { return scalar_scales + 8; }
    float* grad_scale_ptr() { return scalar_scales + 9; }
    float* loss_slot_ptr(int slot) { return scalar_scales + 10 + (slot & 7); }
    float* muon_norm_sq_ptr() { return scalar_scales + 18; }  // up to 64 batched slices

    void sync() const { UDIT_CUDA_CHECK(cudaStreamSynchronize(stream)); }
    void sync_copy() const { UDIT_CUDA_CHECK(cudaStreamSynchronize(copy_stream)); }

    bool is_blackwell_sm120() const { return props.major == 12; }
};

}  // namespace udit
