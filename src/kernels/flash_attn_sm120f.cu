/**
 * @file flash_attn_sm120f.cu
 * @brief High-throughput native Blackwell sm_120f FlashAttention-2 forward & 2-pass backward
 *        for d_head = 64 using inline-PTX cp.async double-buffering, ldmatrix, and
 *        mma.sync.aligned.m16n8k16 with exp2f fast-math and SMEM-staged 128-bit epilogues.
 *
 * Key sm_120f design choices:
 *   - 4 warps (128 threads/CTA), Br = 64, Bc = 64, D = 64, bank-conflict-free SMEM stride = 72.
 *   - Forward uses 2-stage cp.async.cg.shared.global double-buffering (~36.1 KB SMEM < 48 KB)
 *     to overlap global K/V loads with Tensor Core MMAs, plus pre-scaled log2 softmax (exp2f).
 *   - Skips completely masked Q/KV tiles (padded prompts & empty CFG prompts) before loads/MMAs.
 *   - Epilogues stage O / dK / dV / dQ through existing SMEM for coalesced 128-bit uint4 stores.
 *   - 2-pass backward (dedicated dK/dV + dQ kernels) reuses ctx.ensure_norm_bwd_scratch for D_vec.
 *   - Enforces RFC Invariant #3: strict isolation of padded text tokens (k < L && mask[b, k] == 0)
 *     and NaN-free empty-prompt CFG dropout (L_valid == 0 -> exact 0 output & gradients).
 */

#include "udit_kernels.cuh"

namespace udit {

namespace {

constexpr int FA_BR = 64;      // Query tile rows per CTA (4 warps x 16 rows)
constexpr int FA_BC = 64;      // Key/Value tile cols per loop step
constexpr int FA_D = 64;       // Fixed d_head = 64 (RFC Section 2)
constexpr int FA_STRIDE = 72;  // BF16: 64 + 8 padding (144 B/row: 16B aligned, 0 bank conflicts)

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2 = 0.6931471805599453094f;
constexpr float kLog2_448 = 8.8073549220576041074f;

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// XOR-swizzled 64x64 FP8 SMEM layout (64B/row, 4x16B chunks): 0 bank conflicts on ldmatrix & cp.async
__device__ __forceinline__ int swizzle_fp8_off(int r, int chunk16) {
    int swz = chunk16 ^ ((r >> 1) & 3);
    return (r << 6) + (swz << 4);
}

// XOR-swizzled 64x64 BF16 SMEM layout (128B/row, 8x16B chunks): 0 bank conflicts on ldmatrix & cp.async
__device__ __forceinline__ int swizzle_bf16_off(int r, int chunk16) {
    int swz = chunk16 ^ (r & 7);
    return (r << 7) + (swz << 4);
}

__device__ __forceinline__ void atomic_max_abs_f32_fa(float* addr, float val) {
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

__device__ __forceinline__ uint32_t pack_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_fp8_tile_64x64_swz(const fp8_e4m3* __restrict__ src_tile,
                                                        uint8_t* __restrict__ dst, int tid) {
    // 64 rows x 4 uint4 chunks/row = 256 chunks across 128 threads (2 chunks/thread)
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 2;
        int c = chunk & 3;
        *reinterpret_cast<uint4*>(dst + swizzle_fp8_off(r, c)) =
            *reinterpret_cast<const uint4*>(src_tile + (r << 6) + (c << 4));
    }
}

__device__ __forceinline__ void cp_async_load_fp8_tile_64x64_swz(
    const fp8_e4m3* __restrict__ src_tile, uint8_t* __restrict__ dst, int tid) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 2;
        int c = chunk & 3;
        cp_async_16b_zero(dst + swizzle_fp8_off(r, c), src_tile + (r << 6) + (c << 4), true);
    }
}

__device__ __forceinline__ void load_warp_reg_16x64_fp8_swz(const uint8_t* __restrict__ smem_tile,
                                                            uint32_t reg[2][4], int warp_id,
                                                            int lane) {
    int sub = lane >> 3;
    int r_in = (warp_id << 4) + ((sub & 1) << 3) + (lane & 7);
    int c_sub = (sub >> 1);
#pragma unroll
    for (int kd = 0; kd < 2; ++kd) {
        ldmatrix_x4(reg[kd][0], reg[kd][1], reg[kd][2], reg[kd][3],
                    smem_tile + swizzle_fp8_off(r_in, (kd << 1) + c_sub));
    }
}

__device__ __forceinline__ void cp_async_load_bf16_tile_64x64_swz(
    const bf16* __restrict__ src, uint8_t* __restrict__ dst, int b, int h, int row_start,
    int N_tot, int H, int tid) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int c = chunk & 7;
        int g_row = row_start + r;
        bool valid = (g_row < N_tot);
        int safe_row = valid ? g_row : 0;
        size_t g_off = ((static_cast<size_t>(b) * N_tot + safe_row) * H + h) * FA_D + (c << 3);
        cp_async_16b_zero(dst + swizzle_bf16_off(r, c), src + g_off, valid);
    }
}

__device__ __forceinline__ void load_warp_reg_16x64_bf16_swz(const uint8_t* __restrict__ smem_tile,
                                                             uint32_t reg[4][4], int warp_id,
                                                             int lane) {
    int sub = lane >> 3;
    int r_in = (warp_id << 4) + ((sub & 1) << 3) + (lane & 7);
    int c_sub = (sub >> 1);
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        ldmatrix_x4(reg[kd][0], reg[kd][1], reg[kd][2], reg[kd][3],
                    smem_tile + swizzle_bf16_off(r_in, (kd << 1) + c_sub));
    }
}

__device__ __forceinline__ void store_zero_64x64_to_mxfp8(fp8_e4m3* __restrict__ q_dst,
                                                          uint8_t* __restrict__ sf_dst, int b,
                                                          int h, int row_start, int N_tot, int H,
                                                          int tid) {
    int k_blocks = H * 2;
    int num_tile_cols = (k_blocks + 3) >> 2;
    uint2 zero2 = make_uint2(0U, 0U);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int c8 = chunk & 7;
        int col = c8 << 3;
        int g_row = row_start + r;
        if (g_row < N_tot) {
            int row = b * N_tot + g_row;
            size_t g_off = (static_cast<size_t>(row) * H + h) * FA_D + col;
            *reinterpret_cast<uint2*>(q_dst + g_off) = zero2;
            if ((c8 & 3) == 0) {
                int kb = h * 2 + (c8 >> 2);
                sf_dst[mxfp8_sf_swizzle_offset(row, kb, num_tile_cols)] = 127;
            }
        }
    }
}

__device__ __forceinline__ void store_smem_64x64_to_mxfp8(const bf16* __restrict__ src,
                                                          fp8_e4m3* __restrict__ q_dst,
                                                          uint8_t* __restrict__ sf_dst, int b,
                                                          int h, int row_start, int N_tot, int H,
                                                          int tid) {
    int k_blocks = H * 2;
    int num_tile_cols = (k_blocks + 3) >> 2;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int c8 = chunk & 7;
        int col = c8 << 3;
        int g_row = row_start + r;
        bool valid = (g_row < N_tot);
        float vals[8];
        float amax = 0.0f;
        if (valid) {
            uint4 raw = *reinterpret_cast<const uint4*>(src + r * FA_STRIDE + col);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                vals[2 * k] = f.x;
                vals[2 * k + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        if (valid) {
            uint8_t e = encode_ue8m0_from_amax(amax);
            float inv_scale = decode_ue8m0_inv(e);
            __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
                make_float2(vals[0] * inv_scale, vals[1] * inv_scale), __NV_SATFINITE, __NV_E4M3);
            __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
                make_float2(vals[2] * inv_scale, vals[3] * inv_scale), __NV_SATFINITE, __NV_E4M3);
            __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
                make_float2(vals[4] * inv_scale, vals[5] * inv_scale), __NV_SATFINITE, __NV_E4M3);
            __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
                make_float2(vals[6] * inv_scale, vals[7] * inv_scale), __NV_SATFINITE, __NV_E4M3);
            uint2 packed = make_uint2(
                static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            int row = b * N_tot + g_row;
            size_t g_off = (static_cast<size_t>(row) * H + h) * FA_D + col;
            *reinterpret_cast<uint2*>(q_dst + g_off) = packed;
            if ((c8 & 3) == 0) {
                int kb = h * 2 + (c8 >> 2);
                sf_dst[mxfp8_sf_swizzle_offset(row, kb, num_tile_cols)] = e;
            }
        }
    }
}

__device__ __forceinline__ float store_smem_64x64_to_gmem_amax(const bf16* __restrict__ src,
                                                               bf16* __restrict__ dst, int b, int h,
                                                               int row_start, int N_tot, int H,
                                                               int tid) {
    float local_max = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int col = (chunk & 7) << 3;
        int g_row = row_start + r;
        if (g_row < N_tot) {
            uint4 raw = *reinterpret_cast<const uint4*>(src + r * FA_STRIDE + col);
            size_t g_off = ((static_cast<size_t>(b) * N_tot + g_row) * H + h) * FA_D + col;
            *reinterpret_cast<uint4*>(dst + g_off) = raw;
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
    return local_max;
}

// Cooperative 128-bit load of a [64, 64] BF16 tile from [B, N_tot, H, 64] into padded [64, 72] SMEM.
__device__ __forceinline__ void load_tile_64x64_to_smem(const bf16* __restrict__ src,
                                                        bf16* __restrict__ dst, int b, int h,
                                                        int row_start, int N_tot, int H, int tid) {
    // 64 rows x 8 uint4 chunks/row = 512 chunks across 128 threads (4 chunks/thread)
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int col = (chunk & 7) << 3;
        int g_row = row_start + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (g_row < N_tot) {
            size_t g_off = ((static_cast<size_t>(b) * N_tot + g_row) * H + h) * FA_D + col;
            val = *reinterpret_cast<const uint4*>(src + g_off);
        }
        *reinterpret_cast<uint4*>(dst + r * FA_STRIDE + col) = val;
    }
}

// Stage MMA accumulator registers [8][4] into [64, 72] SMEM (bank-conflict free).
__device__ __forceinline__ void stage_acc_to_smem(const float acc[8][4], float scale0, float scale1,
                                                  bf16* __restrict__ dst, int warp_id, int gid,
                                                  int tid4) {
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        int col = nd * 8 + tid4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(dst + r0 * FA_STRIDE + col) =
            __floats2bfloat162_rn(acc[nd][0] * scale0, acc[nd][1] * scale0);
        *reinterpret_cast<__nv_bfloat162*>(dst + r1 * FA_STRIDE + col) =
            __floats2bfloat162_rn(acc[nd][2] * scale1, acc[nd][3] * scale1);
    }
}

// Cooperative coalesced 128-bit store of a [64, 64] BF16 tile from [64, 72] SMEM to global memory.
__device__ __forceinline__ void store_smem_64x64_to_gmem(const bf16* __restrict__ src,
                                                         bf16* __restrict__ dst, int b, int h,
                                                         int row_start, int N_tot, int H, int tid) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int col = (chunk & 7) << 3;
        int g_row = row_start + r;
        if (g_row < N_tot) {
            size_t g_off = ((static_cast<size_t>(b) * N_tot + g_row) * H + h) * FA_D + col;
            *reinterpret_cast<uint4*>(dst + g_off) =
                *reinterpret_cast<const uint4*>(src + r * FA_STRIDE + col);
        }
    }
}

// Cooperative coalesced 128-bit zero store for completely masked output tiles.
__device__ __forceinline__ void store_zero_64x64_to_gmem(bf16* __restrict__ dst, int b, int h,
                                                         int row_start, int N_tot, int H, int tid) {
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = tid + step * 128;
        int r = chunk >> 3;
        int col = (chunk & 7) << 3;
        int g_row = row_start + r;
        if (g_row < N_tot) {
            size_t g_off = ((static_cast<size_t>(b) * N_tot + g_row) * H + h) * FA_D + col;
            *reinterpret_cast<uint4*>(dst + g_off) = zero4;
        }
    }
}

__device__ __forceinline__ void load_warp_reg_16x64(const bf16* __restrict__ smem_tile,
                                                    uint32_t reg[4][4], int warp_id, int lane) {
    int sub = lane >> 3;
    int r_in = (warp_id << 4) + ((sub & 1) << 3) + (lane & 7);
    int c_sub = (sub >> 1) << 3;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        ldmatrix_x4(reg[kd][0], reg[kd][1], reg[kd][2], reg[kd][3],
                    smem_tile + r_in * FA_STRIDE + kd * 16 + c_sub);
    }
}

__device__ __forceinline__ bool is_token_valid(int pos, int N_tot, int L, int b,
                                               const uint8_t* __restrict__ text_mask) {
    if (pos >= N_tot) return false;
    if (pos < L && text_mask != nullptr) {
        return text_mask[static_cast<size_t>(b) * L + pos] != 0;
    }
    return true;
}

// CTA-uniform check whether any token in [tile_start, tile_start + 64) is unmasked.
__device__ __forceinline__ bool tile_has_valid(int tile_start, int N_tot, int L, int b,
                                               const uint8_t* __restrict__ text_mask, int tid) {
    if (tile_start >= N_tot) return false;
    if (text_mask == nullptr || tile_start >= L) return true;
    bool v = (tid < FA_BC) && is_token_valid(tile_start + tid, N_tot, L, b, text_mask);
    return __syncthreads_or(v) != 0;
}

// Warp-uniform 64-bit validity mask for [tile_start, tile_start + 64): zero SMEM, zero __syncthreads!
__device__ __forceinline__ uint64_t tile_valid_mask64(int tile_start, int N_tot, int L, int b,
                                                      const uint8_t* __restrict__ text_mask,
                                                      int lane) {
    if (tile_start >= N_tot) return 0ULL;
    if ((text_mask == nullptr || tile_start >= L) && (tile_start + FA_BC <= N_tot)) {
        return ~0ULL;
    }
    uint32_t lo = __ballot_sync(0xffffffff, is_token_valid(tile_start + lane, N_tot, L, b, text_mask));
    uint32_t hi =
        __ballot_sync(0xffffffff, is_token_valid(tile_start + 32 + lane, N_tot, L, b, text_mask));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

/**
 * @brief Register-accumulated FlashAttention-2 forward kernel for sm_120f (d_head = 64).
 *        Grid: (ceil_div(N_tot, 64), B * H), Block: 128 threads (4 warps).
 *        SMEM: XOR-swizzled sK[2](16 KB) + sV[2](16 KB) = exactly 32,768 B -> 3 CTAs/SM.
 */
__global__ void __launch_bounds__(128, 3)
    flash_attn_sm120f_fwd_kernel(const bf16* __restrict__ Q, const bf16* __restrict__ K,
                                 const bf16* __restrict__ V, const uint8_t* __restrict__ text_mask,
                                 bf16* __restrict__ O, float* __restrict__ lse_out, int B,
                                 int N_tot, int L, int H, float softmax_scale_log2) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;

    int q_start = q_tile * FA_BR;
    if (q_start >= N_tot) return;

    int tid = threadIdx.x;  // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;  // 0..7
    int tid4 = lane & 3;  // 0..3

    uint64_t q_mask = tile_valid_mask64(q_start, N_tot, L, b, text_mask, lane);
    if (q_mask == 0ULL) {
        store_zero_64x64_to_gmem(O, b, h, q_start, N_tot, H, tid);
        if (lse_out != nullptr && tid < FA_BR && (q_start + tid) < N_tot) {
            lse_out[(static_cast<size_t>(b) * H + h) * N_tot + q_start + tid] = -1e30f;
        }
        return;
    }

    int q_local0 = warp_id * 16 + gid;
    int q0 = q_start + q_local0;
    int q1 = q0 + 8;
    bool q0_valid = ((q_mask >> q_local0) & 1ULL) != 0ULL;
    bool q1_valid = ((q_mask >> (q_local0 + 8)) & 1ULL) != 0ULL;

    __shared__ __align__(16) union {
        struct {
            uint8_t sK[2][8192];
            uint8_t sV[2][8192];
        } kv;
        bf16 sO[FA_BR * FA_STRIDE];
    } smem;
    auto& sK = smem.kv.sK;
    auto& sV = smem.kv.sV;

    // Load Q[64, 64] via sK[0] into warp registers q_reg[4][4] (16 regs/thread)
    cp_async_load_bf16_tile_64x64_swz(Q, sK[0], b, h, q_start, N_tot, H, tid);
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    uint32_t q_reg[4][4];
    load_warp_reg_16x64_bf16_swz(sK[0], q_reg, warp_id, lane);
    __syncthreads();

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_reg[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        o_reg[nd][0] = 0.0f;
        o_reg[nd][1] = 0.0f;
        o_reg[nd][2] = 0.0f;
        o_reg[nd][3] = 0.0f;
    }

    int num_kv_tiles = (N_tot + FA_BC - 1) / FA_BC;
    int k_lane_r = lane & 7;
    int k_lane_c = (lane >> 3) & 1;
    int v_lane_r = lane & 15;

    // Find first non-empty KV tile and launch cp.async prefetch into stage 0
    int cur_tile = 0;
    uint64_t cur_kv_mask = 0ULL;
    while (cur_tile < num_kv_tiles) {
        cur_kv_mask = tile_valid_mask64(cur_tile * FA_BC, N_tot, L, b, text_mask, lane);
        if (cur_kv_mask != 0ULL) break;
        ++cur_tile;
    }

    if (cur_tile < num_kv_tiles) {
        int cur_stage = 0;
        int cur_start = cur_tile * FA_BC;
        cp_async_load_bf16_tile_64x64_swz(K, sK[0], b, h, cur_start, N_tot, H, tid);
        cp_async_load_bf16_tile_64x64_swz(V, sV[0], b, h, cur_start, N_tot, H, tid);
        cp_async_commit();

        while (cur_tile < num_kv_tiles) {
            int next_tile = cur_tile + 1;
            uint64_t next_kv_mask = 0ULL;
            while (next_tile < num_kv_tiles) {
                next_kv_mask = tile_valid_mask64(next_tile * FA_BC, N_tot, L, b, text_mask, lane);
                if (next_kv_mask != 0ULL) break;
                ++next_tile;
            }
            int next_stage = cur_stage ^ 1;
            if (next_tile < num_kv_tiles) {
                int next_start = next_tile * FA_BC;
                cp_async_load_bf16_tile_64x64_swz(K, sK[next_stage], b, h, next_start, N_tot, H,
                                                  tid);
                cp_async_load_bf16_tile_64x64_swz(V, sV[next_stage], b, h, next_start, N_tot, H,
                                                  tid);
                cp_async_commit();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const uint8_t* cur_sK = sK[cur_stage];
            const uint8_t* cur_sV = sV[cur_stage];

            // 1. S[16, 64] = Q_reg[16, 64] * cur_sK[64, 64]^T in registers
            float s_reg[8][4];
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                s_reg[nc][0] = 0.0f;
                s_reg[nc][1] = 0.0f;
                s_reg[nc][2] = 0.0f;
                s_reg[nc][3] = 0.0f;
                int k_row = nc * 8 + k_lane_r;
#pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint32_t bk0, bk1;
                    ldmatrix_x2(bk0, bk1, cur_sK + swizzle_bf16_off(k_row, (kd << 1) + k_lane_c));
                    mma_m16n8k16_bf16(s_reg[nc][0], s_reg[nc][1], s_reg[nc][2], s_reg[nc][3],
                                      q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], bk0,
                                      bk1);
                }
            }

            // 2. Mask + scale (log2) + register-level online softmax (fast_exp2f)
            bool tile_unmasked = (cur_kv_mask == ~0ULL);
            float row_max0 = -1e30f;
            float row_max1 = -1e30f;
            if (tile_unmasked) {
                row_max0 = fmaxf(s_reg[0][0], s_reg[0][1]);
                row_max1 = fmaxf(s_reg[0][2], s_reg[0][3]);
#pragma unroll
                for (int nc = 1; nc < 8; ++nc) {
                    row_max0 = fmaxf(row_max0, fmaxf(s_reg[nc][0], s_reg[nc][1]));
                    row_max1 = fmaxf(row_max1, fmaxf(s_reg[nc][2], s_reg[nc][3]));
                }
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));
                row_max0 *= softmax_scale_log2;
                row_max1 *= softmax_scale_log2;
            } else {
#pragma unroll
                for (int nc = 0; nc < 8; ++nc) {
                    int c0 = nc * 8 + tid4 * 2;
                    bool v0 = ((cur_kv_mask >> c0) & 1ULL) != 0ULL;
                    bool v1 = ((cur_kv_mask >> (c0 + 1)) & 1ULL) != 0ULL;
                    s_reg[nc][0] = v0 ? (s_reg[nc][0] * softmax_scale_log2) : -1e30f;
                    s_reg[nc][1] = v1 ? (s_reg[nc][1] * softmax_scale_log2) : -1e30f;
                    s_reg[nc][2] = v0 ? (s_reg[nc][2] * softmax_scale_log2) : -1e30f;
                    s_reg[nc][3] = v1 ? (s_reg[nc][3] * softmax_scale_log2) : -1e30f;
                    row_max0 = fmaxf(row_max0, fmaxf(s_reg[nc][0], s_reg[nc][1]));
                    row_max1 = fmaxf(row_max1, fmaxf(s_reg[nc][2], s_reg[nc][3]));
                }
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));
            }

            bool active0 = q0_valid && (row_max0 > -1e29f);
            bool active1 = q1_valid && (row_max1 > -1e29f);

            if (active0 && row_max0 > m0) {
                if (l0 > 0.0f) {
                    float alpha0 = fast_exp2f(m0 - row_max0);
#pragma unroll
                    for (int nd = 0; nd < 8; ++nd) {
                        o_reg[nd][0] *= alpha0;
                        o_reg[nd][1] *= alpha0;
                    }
                    l0 *= alpha0;
                }
                m0 = row_max0;
            }
            if (active1 && row_max1 > m1) {
                if (l1 > 0.0f) {
                    float alpha1 = fast_exp2f(m1 - row_max1);
#pragma unroll
                    for (int nd = 0; nd < 8; ++nd) {
                        o_reg[nd][2] *= alpha1;
                        o_reg[nd][3] *= alpha1;
                    }
                    l1 *= alpha1;
                }
                m1 = row_max1;
            }

            // Pack P directly into m16n8k16 A-operand registers p_reg[4][4]
            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            uint32_t p_reg[4][4];
            if (tile_unmasked) {
                float neg_m0 = -m0;
                float neg_m1 = -m1;
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    int nc0 = kc * 2;
                    int nc1 = nc0 + 1;
                    float p00 =
                        active0 ? fast_exp2f(fmaf(s_reg[nc0][0], softmax_scale_log2, neg_m0)) : 0.0f;
                    float p01 =
                        active0 ? fast_exp2f(fmaf(s_reg[nc0][1], softmax_scale_log2, neg_m0)) : 0.0f;
                    float p10 =
                        active1 ? fast_exp2f(fmaf(s_reg[nc0][2], softmax_scale_log2, neg_m1)) : 0.0f;
                    float p11 =
                        active1 ? fast_exp2f(fmaf(s_reg[nc0][3], softmax_scale_log2, neg_m1)) : 0.0f;

                    float p02 =
                        active0 ? fast_exp2f(fmaf(s_reg[nc1][0], softmax_scale_log2, neg_m0)) : 0.0f;
                    float p03 =
                        active0 ? fast_exp2f(fmaf(s_reg[nc1][1], softmax_scale_log2, neg_m0)) : 0.0f;
                    float p12 =
                        active1 ? fast_exp2f(fmaf(s_reg[nc1][2], softmax_scale_log2, neg_m1)) : 0.0f;
                    float p13 =
                        active1 ? fast_exp2f(fmaf(s_reg[nc1][3], softmax_scale_log2, neg_m1)) : 0.0f;

                    p_sum0 += (p00 + p01) + (p02 + p03);
                    p_sum1 += (p10 + p11) + (p12 + p13);

                    p_reg[kc][0] = pack_bf162(p00, p01);
                    p_reg[kc][1] = pack_bf162(p10, p11);
                    p_reg[kc][2] = pack_bf162(p02, p03);
                    p_reg[kc][3] = pack_bf162(p12, p13);
                }
            } else {
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    int nc0 = kc * 2;
                    int nc1 = nc0 + 1;
                    int c0 = nc0 * 8 + tid4 * 2;
                    int c2 = nc1 * 8 + tid4 * 2;

                    float p00 = (active0 && ((cur_kv_mask >> c0) & 1ULL))
                                    ? fast_exp2f(s_reg[nc0][0] - m0)
                                    : 0.0f;
                    float p01 = (active0 && ((cur_kv_mask >> (c0 + 1)) & 1ULL))
                                    ? fast_exp2f(s_reg[nc0][1] - m0)
                                    : 0.0f;
                    float p10 = (active1 && ((cur_kv_mask >> c0) & 1ULL))
                                    ? fast_exp2f(s_reg[nc0][2] - m1)
                                    : 0.0f;
                    float p11 = (active1 && ((cur_kv_mask >> (c0 + 1)) & 1ULL))
                                    ? fast_exp2f(s_reg[nc0][3] - m1)
                                    : 0.0f;

                    float p02 = (active0 && ((cur_kv_mask >> c2) & 1ULL))
                                    ? fast_exp2f(s_reg[nc1][0] - m0)
                                    : 0.0f;
                    float p03 = (active0 && ((cur_kv_mask >> (c2 + 1)) & 1ULL))
                                    ? fast_exp2f(s_reg[nc1][1] - m0)
                                    : 0.0f;
                    float p12 = (active1 && ((cur_kv_mask >> c2) & 1ULL))
                                    ? fast_exp2f(s_reg[nc1][2] - m1)
                                    : 0.0f;
                    float p13 = (active1 && ((cur_kv_mask >> (c2 + 1)) & 1ULL))
                                    ? fast_exp2f(s_reg[nc1][3] - m1)
                                    : 0.0f;

                    p_sum0 += (p00 + p01) + (p02 + p03);
                    p_sum1 += (p10 + p11) + (p12 + p13);

                    p_reg[kc][0] = pack_bf162(p00, p01);
                    p_reg[kc][1] = pack_bf162(p10, p11);
                    p_reg[kc][2] = pack_bf162(p02, p03);
                    p_reg[kc][3] = pack_bf162(p12, p13);
                }
            }
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 2);
            if (active0) l0 += p_sum0;
            if (active1) l1 += p_sum1;

            // 3. O_reg[16, 64] += P_reg[16, 64] * cur_sV[64, 64]
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                int k_row = kc * 16 + v_lane_r;
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    uint32_t bv0, bv1;
                    ldmatrix_x2_trans(bv0, bv1, cur_sV + swizzle_bf16_off(k_row, nd));
                    mma_m16n8k16_bf16(o_reg[nd][0], o_reg[nd][1], o_reg[nd][2], o_reg[nd][3],
                                      p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3], bv0,
                                      bv1);
                }
            }

            if (next_tile < num_kv_tiles) {
                __syncthreads();
            }
            cur_tile = next_tile;
            cur_kv_mask = next_kv_mask;
            cur_stage = next_stage;
        }
    }

    // Epilogue: stage normalized O into smem.sO and write coalesced 128-bit uint4 global stores
    __syncthreads();
    float inv_l0 = (q0_valid && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (q1_valid && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    stage_acc_to_smem(o_reg, inv_l0, inv_l1, smem.sO, warp_id, gid, tid4);
    __syncthreads();
    store_smem_64x64_to_gmem(smem.sO, O, b, h, q_start, N_tot, H, tid);

    if (lse_out != nullptr && tid4 == 0) {
        size_t bh_stat_base = (static_cast<size_t>(b) * H + h) * N_tot;
        if (q0 < N_tot) {
            float lse = (q0_valid && l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : -1e30f;
            lse_out[bh_stat_base + q0] = lse;
        }
        if (q1 < N_tot) {
            float lse = (q1_valid && l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : -1e30f;
            lse_out[bh_stat_base + q1] = lse;
        }
    }
}

/**
 * @brief Native Blackwell sm_120f FP8 E4M3 FlashAttention forward (d_head = 64).
 *        Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32, 2-stage cp.async double
 *        buffering with bank-conflict-free XOR-swizzled 64x64 SMEM (16,384 B -> 4 CTAs/SM),
 *        register-ballot 64-bit KV masking, folded log2(448) softmax scaling, and fused epilogue.
 *        EPILOGUE_MODE: 0 = BF16 O, 1 = BF16 O + amax, 2 = direct MXFP8 (q_out + sf_out).
 */
template <int EPILOGUE_MODE>
__global__ void __launch_bounds__(128, 4)
    flash_attn_sm120f_fp8_fwd_kernel(const fp8_e4m3* __restrict__ Q_fp8,
                                     const fp8_e4m3* __restrict__ K_fp8,
                                     const fp8_e4m3* __restrict__ V_fp8_T,
                                     const float* __restrict__ q_scales,
                                     const float* __restrict__ k_scales,
                                     const float* __restrict__ v_scales,
                                     const uint8_t* __restrict__ text_mask,
                                     bf16* __restrict__ O_bf16, float* __restrict__ out_amax,
                                     fp8_e4m3* __restrict__ O_mxfp8,
                                     uint8_t* __restrict__ sf_mxfp8, int B, int N_tot, int L, int H,
                                     int num_tiles, float softmax_scale_log2) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;

    int q_start = q_tile * FA_BR;
    if (q_start >= N_tot) return;

    int tid = threadIdx.x;  // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;

    uint64_t q_mask = tile_valid_mask64(q_start, N_tot, L, b, text_mask, lane);
    if (q_mask == 0ULL) {
        if constexpr (EPILOGUE_MODE == 2) {
            store_zero_64x64_to_mxfp8(O_mxfp8, sf_mxfp8, b, h, q_start, N_tot, H, tid);
        } else {
            store_zero_64x64_to_gmem(O_bf16, b, h, q_start, N_tot, H, tid);
        }
        return;
    }

    int q_local0 = warp_id * 16 + gid;
    bool q0_valid = ((q_mask >> q_local0) & 1ULL) != 0ULL;
    bool q1_valid = ((q_mask >> (q_local0 + 8)) & 1ULL) != 0ULL;

    __shared__ __align__(16) union {
        struct {
            uint8_t sK[2][4096];
            uint8_t sV_T[2][4096];
        } kv;
        bf16 sO[FA_BR * FA_STRIDE];
    } smem;
    auto& sK = smem.kv.sK;
    auto& sV_T = smem.kv.sV_T;

    size_t bh_tile_base = static_cast<size_t>(bh) * num_tiles;
    const fp8_e4m3* q_src = Q_fp8 + (bh_tile_base + q_tile) * 4096ULL;
    float q_scale_log2 = softmax_scale_log2 * q_scales[bh_tile_base + q_tile];

    // Load Q_fp8 [64, 64] via sK[0] into warp registers q_reg[2][4] (8 regs/thread)
    load_fp8_tile_64x64_swz(q_src, sK[0], tid);
    __syncthreads();

    uint32_t q_reg[2][4];
    load_warp_reg_16x64_fp8_swz(sK[0], q_reg, warp_id, lane);
    __syncthreads();

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_reg[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        o_reg[nd][0] = 0.0f;
        o_reg[nd][1] = 0.0f;
        o_reg[nd][2] = 0.0f;
        o_reg[nd][3] = 0.0f;
    }

    int k_lane_r = lane & 7;
    int k_lane_c = (lane >> 3) & 1;

    int cur_tile = 0;
    uint64_t cur_kv_mask = 0ULL;
    while (cur_tile < num_tiles) {
        cur_kv_mask = tile_valid_mask64(cur_tile * FA_BC, N_tot, L, b, text_mask, lane);
        if (cur_kv_mask != 0ULL) break;
        ++cur_tile;
    }

    if (cur_tile < num_tiles) {
        int cur_stage = 0;
        cp_async_load_fp8_tile_64x64_swz(K_fp8 + (bh_tile_base + cur_tile) * 4096ULL, sK[0], tid);
        cp_async_load_fp8_tile_64x64_swz(V_fp8_T + (bh_tile_base + cur_tile) * 4096ULL, sV_T[0],
                                         tid);
        cp_async_commit();

        while (cur_tile < num_tiles) {
            int next_tile = cur_tile + 1;
            uint64_t next_kv_mask = 0ULL;
            while (next_tile < num_tiles) {
                next_kv_mask = tile_valid_mask64(next_tile * FA_BC, N_tot, L, b, text_mask, lane);
                if (next_kv_mask != 0ULL) break;
                ++next_tile;
            }
            int next_stage = cur_stage ^ 1;
            if (next_tile < num_tiles) {
                cp_async_load_fp8_tile_64x64_swz(K_fp8 + (bh_tile_base + next_tile) * 4096ULL,
                                                 sK[next_stage], tid);
                cp_async_load_fp8_tile_64x64_swz(V_fp8_T + (bh_tile_base + next_tile) * 4096ULL,
                                                 sV_T[next_stage], tid);
                cp_async_commit();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const uint8_t* cur_sK = sK[cur_stage];
            const uint8_t* cur_sV_T = sV_T[cur_stage];
            float tile_s_scale_log2 = q_scale_log2 * k_scales[bh_tile_base + cur_tile];
            // Factor of 448 is folded into P via kLog2_448 and cancels identically in o_reg / l
            float v_tile_scale = v_scales[bh_tile_base + cur_tile];

            // 1. S[16, 64] = Q_fp8[16, 64] * K_fp8[64, 64]^T via 16x FP8 mma.m16n8k32
            float s_reg[8][4];
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                s_reg[nc][0] = 0.0f;
                s_reg[nc][1] = 0.0f;
                s_reg[nc][2] = 0.0f;
                s_reg[nc][3] = 0.0f;
                int k_row = nc * 8 + k_lane_r;
#pragma unroll
                for (int kd = 0; kd < 2; ++kd) {
                    uint32_t bk0, bk1;
                    ldmatrix_x2(bk0, bk1, cur_sK + swizzle_fp8_off(k_row, (kd << 1) + k_lane_c));
                    mma_m16n8k32_e4m3(s_reg[nc][0], s_reg[nc][1], s_reg[nc][2], s_reg[nc][3],
                                      q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], bk0,
                                      bk1);
                }
            }

            // 2. Online softmax + pack P_fp8 directly into m16n8k32 A-operand p_reg[2][4]
            bool tile_unmasked = (cur_kv_mask == ~0ULL);
            float row_max0 = -1e30f;
            float row_max1 = -1e30f;
            if (tile_unmasked) {
                row_max0 = fmaxf(s_reg[0][0], s_reg[0][1]);
                row_max1 = fmaxf(s_reg[0][2], s_reg[0][3]);
#pragma unroll
                for (int nc = 1; nc < 8; ++nc) {
                    row_max0 = fmaxf(row_max0, fmaxf(s_reg[nc][0], s_reg[nc][1]));
                    row_max1 = fmaxf(row_max1, fmaxf(s_reg[nc][2], s_reg[nc][3]));
                }
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));
                row_max0 *= tile_s_scale_log2;
                row_max1 *= tile_s_scale_log2;
            } else {
#pragma unroll
                for (int nc = 0; nc < 8; ++nc) {
                    int c0 = nc * 8 + tid4 * 2;
                    bool v0 = ((cur_kv_mask >> c0) & 1ULL) != 0ULL;
                    bool v1 = ((cur_kv_mask >> (c0 + 1)) & 1ULL) != 0ULL;
                    s_reg[nc][0] = v0 ? (s_reg[nc][0] * tile_s_scale_log2) : -1e30f;
                    s_reg[nc][1] = v1 ? (s_reg[nc][1] * tile_s_scale_log2) : -1e30f;
                    s_reg[nc][2] = v0 ? (s_reg[nc][2] * tile_s_scale_log2) : -1e30f;
                    s_reg[nc][3] = v1 ? (s_reg[nc][3] * tile_s_scale_log2) : -1e30f;
                    row_max0 = fmaxf(row_max0, fmaxf(s_reg[nc][0], s_reg[nc][1]));
                    row_max1 = fmaxf(row_max1, fmaxf(s_reg[nc][2], s_reg[nc][3]));
                }
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));
            }

            bool active0 = q0_valid && (row_max0 > -1e29f);
            bool active1 = q1_valid && (row_max1 > -1e29f);

            if (active0 && row_max0 > m0) {
                if (l0 > 0.0f) {
                    float alpha0 = fast_exp2f(m0 - row_max0);
#pragma unroll
                    for (int nd = 0; nd < 8; ++nd) {
                        o_reg[nd][0] *= alpha0;
                        o_reg[nd][1] *= alpha0;
                    }
                    l0 *= alpha0;
                }
                m0 = row_max0;
            }
            if (active1 && row_max1 > m1) {
                if (l1 > 0.0f) {
                    float alpha1 = fast_exp2f(m1 - row_max1);
#pragma unroll
                    for (int nd = 0; nd < 8; ++nd) {
                        o_reg[nd][2] *= alpha1;
                        o_reg[nd][3] *= alpha1;
                    }
                    l1 *= alpha1;
                }
                m1 = row_max1;
            }

            float bias0 = kLog2_448 - m0;
            float bias1 = kLog2_448 - m1;
            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            uint32_t p_reg[2][4];
            if (tile_unmasked) {
#pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    int n0 = kc * 4;
                    int n1 = n0 + 1;
                    int n2 = n0 + 2;
                    int n3 = n0 + 3;

                    float a0 = active0 ? fast_exp2f(fmaf(s_reg[n0][0], tile_s_scale_log2, bias0)) : 0.0f;
                    float a1 = active0 ? fast_exp2f(fmaf(s_reg[n0][1], tile_s_scale_log2, bias0)) : 0.0f;
                    float b0 = active0 ? fast_exp2f(fmaf(s_reg[n1][0], tile_s_scale_log2, bias0)) : 0.0f;
                    float b1 = active0 ? fast_exp2f(fmaf(s_reg[n1][1], tile_s_scale_log2, bias0)) : 0.0f;
                    float c0 = active0 ? fast_exp2f(fmaf(s_reg[n2][0], tile_s_scale_log2, bias0)) : 0.0f;
                    float c1 = active0 ? fast_exp2f(fmaf(s_reg[n2][1], tile_s_scale_log2, bias0)) : 0.0f;
                    float d0 = active0 ? fast_exp2f(fmaf(s_reg[n3][0], tile_s_scale_log2, bias0)) : 0.0f;
                    float d1 = active0 ? fast_exp2f(fmaf(s_reg[n3][1], tile_s_scale_log2, bias0)) : 0.0f;

                    float e0 = active1 ? fast_exp2f(fmaf(s_reg[n0][2], tile_s_scale_log2, bias1)) : 0.0f;
                    float e1 = active1 ? fast_exp2f(fmaf(s_reg[n0][3], tile_s_scale_log2, bias1)) : 0.0f;
                    float f0 = active1 ? fast_exp2f(fmaf(s_reg[n1][2], tile_s_scale_log2, bias1)) : 0.0f;
                    float f1 = active1 ? fast_exp2f(fmaf(s_reg[n1][3], tile_s_scale_log2, bias1)) : 0.0f;
                    float g0 = active1 ? fast_exp2f(fmaf(s_reg[n2][2], tile_s_scale_log2, bias1)) : 0.0f;
                    float g1 = active1 ? fast_exp2f(fmaf(s_reg[n2][3], tile_s_scale_log2, bias1)) : 0.0f;
                    float h0 = active1 ? fast_exp2f(fmaf(s_reg[n3][2], tile_s_scale_log2, bias1)) : 0.0f;
                    float h1 = active1 ? fast_exp2f(fmaf(s_reg[n3][3], tile_s_scale_log2, bias1)) : 0.0f;

                    p_sum0 += (a0 + a1 + b0 + b1) + (c0 + c1 + d0 + d1);
                    p_sum1 += (e0 + e1 + f0 + f1) + (g0 + g1 + h0 + h1);

                    p_reg[kc][0] = pack_e4m3x4(a0, a1, b0, b1);
                    p_reg[kc][1] = pack_e4m3x4(e0, e1, f0, f1);
                    p_reg[kc][2] = pack_e4m3x4(c0, c1, d0, d1);
                    p_reg[kc][3] = pack_e4m3x4(g0, g1, h0, h1);
                }
            } else {
#pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    int n0 = kc * 4;
                    int n1 = n0 + 1;
                    int n2 = n0 + 2;
                    int n3 = n0 + 3;
                    int k0 = n0 * 8 + tid4 * 2;
                    int k1 = n1 * 8 + tid4 * 2;
                    int k2 = n2 * 8 + tid4 * 2;
                    int k3 = n3 * 8 + tid4 * 2;

                    float a0 = (active0 && ((cur_kv_mask >> k0) & 1ULL)) ? fast_exp2f(s_reg[n0][0] + bias0) : 0.0f;
                    float a1 = (active0 && ((cur_kv_mask >> (k0 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n0][1] + bias0) : 0.0f;
                    float b0 = (active0 && ((cur_kv_mask >> k1) & 1ULL)) ? fast_exp2f(s_reg[n1][0] + bias0) : 0.0f;
                    float b1 = (active0 && ((cur_kv_mask >> (k1 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n1][1] + bias0) : 0.0f;
                    float c0 = (active0 && ((cur_kv_mask >> k2) & 1ULL)) ? fast_exp2f(s_reg[n2][0] + bias0) : 0.0f;
                    float c1 = (active0 && ((cur_kv_mask >> (k2 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n2][1] + bias0) : 0.0f;
                    float d0 = (active0 && ((cur_kv_mask >> k3) & 1ULL)) ? fast_exp2f(s_reg[n3][0] + bias0) : 0.0f;
                    float d1 = (active0 && ((cur_kv_mask >> (k3 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n3][1] + bias0) : 0.0f;

                    float e0 = (active1 && ((cur_kv_mask >> k0) & 1ULL)) ? fast_exp2f(s_reg[n0][2] + bias1) : 0.0f;
                    float e1 = (active1 && ((cur_kv_mask >> (k0 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n0][3] + bias1) : 0.0f;
                    float f0 = (active1 && ((cur_kv_mask >> k1) & 1ULL)) ? fast_exp2f(s_reg[n1][2] + bias1) : 0.0f;
                    float f1 = (active1 && ((cur_kv_mask >> (k1 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n1][3] + bias1) : 0.0f;
                    float g0 = (active1 && ((cur_kv_mask >> k2) & 1ULL)) ? fast_exp2f(s_reg[n2][2] + bias1) : 0.0f;
                    float g1 = (active1 && ((cur_kv_mask >> (k2 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n2][3] + bias1) : 0.0f;
                    float h0 = (active1 && ((cur_kv_mask >> k3) & 1ULL)) ? fast_exp2f(s_reg[n3][2] + bias1) : 0.0f;
                    float h1 = (active1 && ((cur_kv_mask >> (k3 + 1)) & 1ULL)) ? fast_exp2f(s_reg[n3][3] + bias1) : 0.0f;

                    p_sum0 += (a0 + a1 + b0 + b1) + (c0 + c1 + d0 + d1);
                    p_sum1 += (e0 + e1 + f0 + f1) + (g0 + g1 + h0 + h1);

                    p_reg[kc][0] = pack_e4m3x4(a0, a1, b0, b1);
                    p_reg[kc][1] = pack_e4m3x4(e0, e1, f0, f1);
                    p_reg[kc][2] = pack_e4m3x4(c0, c1, d0, d1);
                    p_reg[kc][3] = pack_e4m3x4(g0, g1, h0, h1);
                }
            }
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 2);
            if (active0) l0 += p_sum0;
            if (active1) l1 += p_sum1;

            // 3. O_reg[16, 64] += v_scale * (P_fp8[16, 64] * V_fp8_T[64, 64]^T)
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                int d_row = nd * 8 + k_lane_r;
#pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    uint32_t bv0, bv1;
                    ldmatrix_x2(bv0, bv1,
                                cur_sV_T + swizzle_fp8_off(d_row, (kc << 1) + k_lane_c));
                    mma_m16n8k32_e4m3(t0, t1, t2, t3, p_reg[kc][0], p_reg[kc][1], p_reg[kc][2],
                                      p_reg[kc][3], bv0, bv1);
                }
                o_reg[nd][0] = fmaf(t0, v_tile_scale, o_reg[nd][0]);
                o_reg[nd][1] = fmaf(t1, v_tile_scale, o_reg[nd][1]);
                o_reg[nd][2] = fmaf(t2, v_tile_scale, o_reg[nd][2]);
                o_reg[nd][3] = fmaf(t3, v_tile_scale, o_reg[nd][3]);
            }

            if (next_tile < num_tiles) {
                __syncthreads();
            }
            cur_tile = next_tile;
            cur_kv_mask = next_kv_mask;
            cur_stage = next_stage;
        }
    }

    // Epilogue: stage normalized O into smem.sO (9216 B <= 16384 B) and store
    __syncthreads();
    float inv_l0 = (q0_valid && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (q1_valid && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    bf16* sO = smem.sO;
    stage_acc_to_smem(o_reg, inv_l0, inv_l1, sO, warp_id, gid, tid4);
    __syncthreads();

    if constexpr (EPILOGUE_MODE == 2) {
        store_smem_64x64_to_mxfp8(sO, O_mxfp8, sf_mxfp8, b, h, q_start, N_tot, H, tid);
    } else if constexpr (EPILOGUE_MODE == 1) {
        float local_max = store_smem_64x64_to_gmem_amax(sO, O_bf16, b, h, q_start, N_tot, H, tid);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
        }
        __shared__ float s_amax[4];
        if (lane == 0) s_amax[warp_id] = local_max;
        __syncthreads();
        if (warp_id == 0) {
            float best = (lane < 4) ? s_amax[lane] : 0.0f;
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, 2));
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, 1));
            if (lane == 0 && best > 0.0f) {
                atomic_max_abs_f32_fa(out_amax, best);
            }
        }
    } else {
        store_smem_64x64_to_gmem(sO, O_bf16, b, h, q_start, N_tot, H, tid);
    }
}

/**
 * @brief Precompute D_i = sum_d dO[i, d] * O[i, d] for FlashAttention backward.
 *        128 threads/CTA (16 rows/CTA, 8 lanes/row x 128-bit uint4 = 64 BF16s/row).
 */
__global__ void flash_attn_bwd_precompute_D_kernel(const bf16* __restrict__ O,
                                                   const bf16* __restrict__ dO,
                                                   float* __restrict__ D_out, int B, int N_tot,
                                                   int H) {
    int total_rows = B * N_tot * H;
    int row_idx = blockIdx.x * 16 + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    bool valid = (row_idx < total_rows);

    float acc = 0.0f;
    if (valid) {
        size_t off = static_cast<size_t>(row_idx) * FA_D + lane8 * 8;
        uint4 o_vec = *reinterpret_cast<const uint4*>(O + off);
        uint4 do_vec = *reinterpret_cast<const uint4*>(dO + off);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&o_vec);
        const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(&do_vec);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fo = __bfloat1622float2(o2[k]);
            float2 fdo = __bfloat1622float2(do2[k]);
            acc += fo.x * fdo.x + fo.y * fdo.y;
        }
    }

    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);

    if (valid && lane8 == 0) {
        int h = row_idx % H;
        int bn = row_idx / H;
        int n = bn % N_tot;
        int b = bn / N_tot;
        D_out[(static_cast<size_t>(b) * H + h) * N_tot + n] = acc;
    }
}

/**
 * @brief FlashAttention-2 backward pass 1: KV-parallel dK, dV kernel (zero atomicAdd).
 *        Each CTA owns 64 KV rows (4 warps x 16), keeps K, V, dK, dV in registers,
 *        uses exp2f + masked tile skipping + SMEM-staged coalesced 128-bit epilogue stores.
 */
__global__ void __launch_bounds__(128, 2)
    flash_attn_sm120f_bwd_dkv_kernel(const bf16* __restrict__ Q, const bf16* __restrict__ K,
                                     const bf16* __restrict__ V, const bf16* __restrict__ dO,
                                     const float* __restrict__ lse, const float* __restrict__ D_vec,
                                     const uint8_t* __restrict__ text_mask, bf16* __restrict__ dK,
                                     bf16* __restrict__ dV, int B, int N_tot, int L, int H,
                                     float softmax_scale, float softmax_scale_log2) {
    int kv_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;

    int kv_start = kv_tile * FA_BC;
    if (kv_start >= N_tot) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;

    int k0 = kv_start + warp_id * 16 + gid;
    int k1 = k0 + 8;
    bool k0_valid = is_token_valid(k0, N_tot, L, b, text_mask);
    bool k1_valid = is_token_valid(k1, N_tot, L, b, text_mask);

    // Fast exit for completely masked KV tiles
    if (!__syncthreads_or(k0_valid || k1_valid)) {
        store_zero_64x64_to_gmem(dK, b, h, kv_start, N_tot, H, tid);
        store_zero_64x64_to_gmem(dV, b, h, kv_start, N_tot, H, tid);
        return;
    }

    __shared__ __align__(16) bf16 sQ[FA_BR * FA_STRIDE];
    __shared__ __align__(16) bf16 sdO[FA_BR * FA_STRIDE];
    __shared__ float s_lse_log2[FA_BR];
    __shared__ float s_D[FA_BR];
    __shared__ uint8_t s_q_valid[FA_BR];

    // Load K and V into registers via shared memory staging
    load_tile_64x64_to_smem(K, sQ, b, h, kv_start, N_tot, H, tid);
    load_tile_64x64_to_smem(V, sdO, b, h, kv_start, N_tot, H, tid);
    __syncthreads();

    uint32_t k_reg[4][4];
    uint32_t v_reg[4][4];
    load_warp_reg_16x64(sQ, k_reg, warp_id, lane);
    load_warp_reg_16x64(sdO, v_reg, warp_id, lane);
    __syncthreads();

    float dk_reg[8][4];
    float dv_reg[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        dk_reg[nd][0] = 0.0f;
        dk_reg[nd][1] = 0.0f;
        dk_reg[nd][2] = 0.0f;
        dk_reg[nd][3] = 0.0f;
        dv_reg[nd][0] = 0.0f;
        dv_reg[nd][1] = 0.0f;
        dv_reg[nd][2] = 0.0f;
        dv_reg[nd][3] = 0.0f;
    }

    size_t bh_stat_base = (static_cast<size_t>(b) * H + h) * N_tot;
    int num_q_tiles = (N_tot + FA_BR - 1) / FA_BR;
    int q_lane_r = lane & 7;
    int q_lane_c = ((lane >> 3) & 1) << 3;
    int t_lane_r = lane & 15;

    for (int q_tile = 0; q_tile < num_q_tiles; ++q_tile) {
        int q_start = q_tile * FA_BR;
        if (!tile_has_valid(q_start, N_tot, L, b, text_mask, tid)) continue;

        load_tile_64x64_to_smem(Q, sQ, b, h, q_start, N_tot, H, tid);
        load_tile_64x64_to_smem(dO, sdO, b, h, q_start, N_tot, H, tid);
        if (tid < FA_BR) {
            int q_pos = q_start + tid;
            bool vq = is_token_valid(q_pos, N_tot, L, b, text_mask);
            float lse_v = (q_pos < N_tot) ? lse[bh_stat_base + q_pos] : -1e30f;
            s_q_valid[tid] = (vq && (lse_v > -1e29f)) ? 1 : 0;
            s_lse_log2[tid] = (lse_v > -1e29f) ? (lse_v * kLog2E) : -1e30f;
            s_D[tid] = (q_pos < N_tot) ? D_vec[bh_stat_base + q_pos] : 0.0f;
        }
        __syncthreads();

        // Process 4 chunks of 16 Q rows each -> low register footprint
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            int q_base = kc * 16;
            float st[2][4];
            float dpt[2][4];
#pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                st[n2][0] = 0.0f;
                st[n2][1] = 0.0f;
                st[n2][2] = 0.0f;
                st[n2][3] = 0.0f;
                dpt[n2][0] = 0.0f;
                dpt[n2][1] = 0.0f;
                dpt[n2][2] = 0.0f;
                dpt[n2][3] = 0.0f;
                int qr = q_base + n2 * 8 + q_lane_r;
#pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint32_t bq0, bq1, bdo0, bdo1;
                    ldmatrix_x2(bq0, bq1, sQ + qr * FA_STRIDE + kd * 16 + q_lane_c);
                    mma_m16n8k16_bf16(st[n2][0], st[n2][1], st[n2][2], st[n2][3], k_reg[kd][0],
                                      k_reg[kd][1], k_reg[kd][2], k_reg[kd][3], bq0, bq1);
                    ldmatrix_x2(bdo0, bdo1, sdO + qr * FA_STRIDE + kd * 16 + q_lane_c);
                    mma_m16n8k16_bf16(dpt[n2][0], dpt[n2][1], dpt[n2][2], dpt[n2][3], v_reg[kd][0],
                                      v_reg[kd][1], v_reg[kd][2], v_reg[kd][3], bdo0, bdo1);
                }
            }

            // Compute P^T and dS^T in registers for these 16 Q rows
            int c0 = q_base + tid4 * 2;
            int c2 = q_base + 8 + tid4 * 2;
            float lse0 = s_lse_log2[c0], lse1 = s_lse_log2[c0 + 1], lse2 = s_lse_log2[c2],
                  lse3 = s_lse_log2[c2 + 1];
            float d0 = s_D[c0], d1 = s_D[c0 + 1], d2 = s_D[c2], d3 = s_D[c2 + 1];
            bool vq0 = (s_q_valid[c0] != 0);
            bool vq1 = (s_q_valid[c0 + 1] != 0);
            bool vq2 = (s_q_valid[c2] != 0);
            bool vq3 = (s_q_valid[c2 + 1] != 0);

            float p00 =
                (k0_valid && vq0) ? fast_exp2f(fmaf(st[0][0], softmax_scale_log2, -lse0)) : 0.0f;
            float p01 =
                (k0_valid && vq1) ? fast_exp2f(fmaf(st[0][1], softmax_scale_log2, -lse1)) : 0.0f;
            float p10 =
                (k1_valid && vq0) ? fast_exp2f(fmaf(st[0][2], softmax_scale_log2, -lse0)) : 0.0f;
            float p11 =
                (k1_valid && vq1) ? fast_exp2f(fmaf(st[0][3], softmax_scale_log2, -lse1)) : 0.0f;
            float p02 =
                (k0_valid && vq2) ? fast_exp2f(fmaf(st[1][0], softmax_scale_log2, -lse2)) : 0.0f;
            float p03 =
                (k0_valid && vq3) ? fast_exp2f(fmaf(st[1][1], softmax_scale_log2, -lse3)) : 0.0f;
            float p12 =
                (k1_valid && vq2) ? fast_exp2f(fmaf(st[1][2], softmax_scale_log2, -lse2)) : 0.0f;
            float p13 =
                (k1_valid && vq3) ? fast_exp2f(fmaf(st[1][3], softmax_scale_log2, -lse3)) : 0.0f;

            uint32_t pt0 = pack_bf162(p00, p01);
            uint32_t pt1 = pack_bf162(p10, p11);
            uint32_t pt2 = pack_bf162(p02, p03);
            uint32_t pt3 = pack_bf162(p12, p13);

            uint32_t dst0 = pack_bf162(p00 * (dpt[0][0] - d0) * softmax_scale,
                                       p01 * (dpt[0][1] - d1) * softmax_scale);
            uint32_t dst1 = pack_bf162(p10 * (dpt[0][2] - d0) * softmax_scale,
                                       p11 * (dpt[0][3] - d1) * softmax_scale);
            uint32_t dst2 = pack_bf162(p02 * (dpt[1][0] - d2) * softmax_scale,
                                       p03 * (dpt[1][1] - d3) * softmax_scale);
            uint32_t dst3 = pack_bf162(p12 * (dpt[1][2] - d2) * softmax_scale,
                                       p13 * (dpt[1][3] - d3) * softmax_scale);

            int qr_t = q_base + t_lane_r;
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, sdO + qr_t * FA_STRIDE + nd * 8);
                mma_m16n8k16_bf16(dv_reg[nd][0], dv_reg[nd][1], dv_reg[nd][2], dv_reg[nd][3], pt0,
                                  pt1, pt2, pt3, b0, b1);
                ldmatrix_x2_trans(b0, b1, sQ + qr_t * FA_STRIDE + nd * 8);
                mma_m16n8k16_bf16(dk_reg[nd][0], dk_reg[nd][1], dk_reg[nd][2], dk_reg[nd][3], dst0,
                                  dst1, dst2, dst3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Epilogue: stage dK -> sQ and dV -> sdO, then coalesced 128-bit uint4 stores
    float mask0 = k0_valid ? 1.0f : 0.0f;
    float mask1 = k1_valid ? 1.0f : 0.0f;
    stage_acc_to_smem(dk_reg, mask0, mask1, sQ, warp_id, gid, tid4);
    stage_acc_to_smem(dv_reg, mask0, mask1, sdO, warp_id, gid, tid4);
    __syncthreads();
    store_smem_64x64_to_gmem(sQ, dK, b, h, kv_start, N_tot, H, tid);
    store_smem_64x64_to_gmem(sdO, dV, b, h, kv_start, N_tot, H, tid);
}

/**
 * @brief FlashAttention-2 backward pass 2: Q-parallel dQ kernel (zero atomicAdd).
 *        Each CTA owns 64 Q rows (4 warps x 16), keeps Q, dO, dQ in registers,
 *        uses exp2f + masked KV tile skipping + SMEM-staged coalesced 128-bit epilogue stores.
 */
__global__ void __launch_bounds__(128, 3)
    flash_attn_sm120f_bwd_dq_kernel(const bf16* __restrict__ Q, const bf16* __restrict__ K,
                                    const bf16* __restrict__ V, const bf16* __restrict__ dO,
                                    const float* __restrict__ lse, const float* __restrict__ D_vec,
                                    const uint8_t* __restrict__ text_mask, bf16* __restrict__ dQ,
                                    int B, int N_tot, int L, int H, float softmax_scale,
                                    float softmax_scale_log2) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;

    int q_start = q_tile * FA_BR;
    if (q_start >= N_tot) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;

    size_t bh_stat_base = (static_cast<size_t>(b) * H + h) * N_tot;
    int q0 = q_start + warp_id * 16 + gid;
    int q1 = q0 + 8;
    float lse0_raw = (q0 < N_tot) ? lse[bh_stat_base + q0] : -1e30f;
    float lse1_raw = (q1 < N_tot) ? lse[bh_stat_base + q1] : -1e30f;
    float d0 = (q0 < N_tot) ? D_vec[bh_stat_base + q0] : 0.0f;
    float d1 = (q1 < N_tot) ? D_vec[bh_stat_base + q1] : 0.0f;
    bool q0_valid = is_token_valid(q0, N_tot, L, b, text_mask) && (lse0_raw > -1e29f);
    bool q1_valid = is_token_valid(q1, N_tot, L, b, text_mask) && (lse1_raw > -1e29f);

    // Fast exit for completely masked Q tiles
    if (!__syncthreads_or(q0_valid || q1_valid)) {
        store_zero_64x64_to_gmem(dQ, b, h, q_start, N_tot, H, tid);
        return;
    }

    float lse0_log2 = q0_valid ? (lse0_raw * kLog2E) : -1e30f;
    float lse1_log2 = q1_valid ? (lse1_raw * kLog2E) : -1e30f;

    __shared__ __align__(16) bf16 sK[FA_BC * FA_STRIDE];
    __shared__ __align__(16) bf16 sV[FA_BC * FA_STRIDE];
    __shared__ uint8_t s_k_valid[FA_BC];

    load_tile_64x64_to_smem(Q, sK, b, h, q_start, N_tot, H, tid);
    load_tile_64x64_to_smem(dO, sV, b, h, q_start, N_tot, H, tid);
    __syncthreads();

    uint32_t q_reg[4][4];
    uint32_t do_reg[4][4];
    load_warp_reg_16x64(sK, q_reg, warp_id, lane);
    load_warp_reg_16x64(sV, do_reg, warp_id, lane);
    __syncthreads();

    float dq_reg[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        dq_reg[nd][0] = 0.0f;
        dq_reg[nd][1] = 0.0f;
        dq_reg[nd][2] = 0.0f;
        dq_reg[nd][3] = 0.0f;
    }

    int num_kv_tiles = (N_tot + FA_BC - 1) / FA_BC;
    int k_lane_r = lane & 7;
    int k_lane_c = ((lane >> 3) & 1) << 3;
    int t_lane_r = lane & 15;

    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        int kv_start = kv_tile * FA_BC;
        if (!tile_has_valid(kv_start, N_tot, L, b, text_mask, tid)) continue;

        load_tile_64x64_to_smem(K, sK, b, h, kv_start, N_tot, H, tid);
        load_tile_64x64_to_smem(V, sV, b, h, kv_start, N_tot, H, tid);
        if (tid < FA_BC) {
            s_k_valid[tid] = is_token_valid(kv_start + tid, N_tot, L, b, text_mask) ? 1 : 0;
        }
        __syncthreads();

#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            int k_base = kc * 16;
            float s_sub[2][4];
            float dp_sub[2][4];
#pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                s_sub[n2][0] = 0.0f;
                s_sub[n2][1] = 0.0f;
                s_sub[n2][2] = 0.0f;
                s_sub[n2][3] = 0.0f;
                dp_sub[n2][0] = 0.0f;
                dp_sub[n2][1] = 0.0f;
                dp_sub[n2][2] = 0.0f;
                dp_sub[n2][3] = 0.0f;
                int kr = k_base + n2 * 8 + k_lane_r;
#pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint32_t bk0, bk1, bv0, bv1;
                    ldmatrix_x2(bk0, bk1, sK + kr * FA_STRIDE + kd * 16 + k_lane_c);
                    mma_m16n8k16_bf16(s_sub[n2][0], s_sub[n2][1], s_sub[n2][2], s_sub[n2][3],
                                      q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], bk0,
                                      bk1);
                    ldmatrix_x2(bv0, bv1, sV + kr * FA_STRIDE + kd * 16 + k_lane_c);
                    mma_m16n8k16_bf16(dp_sub[n2][0], dp_sub[n2][1], dp_sub[n2][2], dp_sub[n2][3],
                                      do_reg[kd][0], do_reg[kd][1], do_reg[kd][2], do_reg[kd][3],
                                      bv0, bv1);
                }
            }

            int c0 = k_base + tid4 * 2;
            int c2 = k_base + 8 + tid4 * 2;
            bool vk0 = (s_k_valid[c0] != 0);
            bool vk1 = (s_k_valid[c0 + 1] != 0);
            bool vk2 = (s_k_valid[c2] != 0);
            bool vk3 = (s_k_valid[c2 + 1] != 0);

            float p00 =
                (q0_valid && vk0) ? fast_exp2f(fmaf(s_sub[0][0], softmax_scale_log2, -lse0_log2)) : 0.0f;
            float p01 =
                (q0_valid && vk1) ? fast_exp2f(fmaf(s_sub[0][1], softmax_scale_log2, -lse0_log2)) : 0.0f;
            float p10 =
                (q1_valid && vk0) ? fast_exp2f(fmaf(s_sub[0][2], softmax_scale_log2, -lse1_log2)) : 0.0f;
            float p11 =
                (q1_valid && vk1) ? fast_exp2f(fmaf(s_sub[0][3], softmax_scale_log2, -lse1_log2)) : 0.0f;
            float p02 =
                (q0_valid && vk2) ? fast_exp2f(fmaf(s_sub[1][0], softmax_scale_log2, -lse0_log2)) : 0.0f;
            float p03 =
                (q0_valid && vk3) ? fast_exp2f(fmaf(s_sub[1][1], softmax_scale_log2, -lse0_log2)) : 0.0f;
            float p12 =
                (q1_valid && vk2) ? fast_exp2f(fmaf(s_sub[1][2], softmax_scale_log2, -lse1_log2)) : 0.0f;
            float p13 =
                (q1_valid && vk3) ? fast_exp2f(fmaf(s_sub[1][3], softmax_scale_log2, -lse1_log2)) : 0.0f;

            uint32_t ds0 = pack_bf162(p00 * (dp_sub[0][0] - d0) * softmax_scale,
                                      p01 * (dp_sub[0][1] - d0) * softmax_scale);
            uint32_t ds1 = pack_bf162(p10 * (dp_sub[0][2] - d1) * softmax_scale,
                                      p11 * (dp_sub[0][3] - d1) * softmax_scale);
            uint32_t ds2 = pack_bf162(p02 * (dp_sub[1][0] - d0) * softmax_scale,
                                      p03 * (dp_sub[1][1] - d0) * softmax_scale);
            uint32_t ds3 = pack_bf162(p12 * (dp_sub[1][2] - d1) * softmax_scale,
                                      p13 * (dp_sub[1][3] - d1) * softmax_scale);

            int kr_t = k_base + t_lane_r;
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                uint32_t bk0, bk1;
                ldmatrix_x2_trans(bk0, bk1, sK + kr_t * FA_STRIDE + nd * 8);
                mma_m16n8k16_bf16(dq_reg[nd][0], dq_reg[nd][1], dq_reg[nd][2], dq_reg[nd][3], ds0,
                                  ds1, ds2, ds3, bk0, bk1);
            }
        }
        __syncthreads();
    }

    // Epilogue: stage dQ -> sK and write coalesced 128-bit uint4 stores
    float mask0 = q0_valid ? 1.0f : 0.0f;
    float mask1 = q1_valid ? 1.0f : 0.0f;
    stage_acc_to_smem(dq_reg, mask0, mask1, sK, warp_id, gid, tid4);
    __syncthreads();
    store_smem_64x64_to_gmem(sK, dQ, b, h, q_start, N_tot, H, tid);
}

}  // namespace

void flash_attn_sm120f_fwd(CudaContext& ctx, const bf16* Q, const bf16* K, const bf16* V,
                           const uint8_t* text_mask, bf16* O, float* lse, int B, int N_tot, int L,
                           int H, int d_head, float softmax_scale) {
    if (d_head != FA_D) {
        throw std::invalid_argument("flash_attn_sm120f_fwd requires d_head == 64");
    }
    if (B <= 0 || N_tot <= 0 || H <= 0) return;

    float softmax_scale_log2 = softmax_scale * kLog2E;
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(N_tot), FA_BR)),
              static_cast<unsigned>(B * H));
    flash_attn_sm120f_fwd_kernel<<<grid, 128, 0, ctx.stream>>>(
        Q, K, V, text_mask, O, lse, B, N_tot, L, H, softmax_scale_log2);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void flash_attn_sm120f_fp8_fwd(CudaContext& ctx, const fp8_e4m3* Q_fp8, const fp8_e4m3* K_fp8,
                               const fp8_e4m3* V_fp8_T, const float* q_scales,
                               const float* k_scales, const float* v_scales,
                               const uint8_t* text_mask, bf16* O_bf16_opt, float* out_amax_opt,
                               fp8_e4m3* O_mxfp8_opt, uint8_t* sf_mxfp8_opt, int B, int N_tot,
                               int L, int H, int d_head, float softmax_scale) {
    if (d_head != FA_D) {
        throw std::invalid_argument("flash_attn_sm120f_fp8_fwd requires d_head == 64");
    }
    if (B <= 0 || N_tot <= 0 || H <= 0) return;

    int num_tiles = (N_tot + FA_BR - 1) / FA_BR;
    float softmax_scale_log2 = softmax_scale * kLog2E;
    dim3 grid(static_cast<unsigned>(num_tiles), static_cast<unsigned>(B * H));
    if (O_mxfp8_opt != nullptr && sf_mxfp8_opt != nullptr) {
        if (((B * N_tot) % 128) != 0 || ((H * FA_D) % 128) != 0) {
            throw std::invalid_argument(
                "flash_attn_sm120f_fp8_fwd MXFP8 epilogue requires (B*N_tot)%128==0 and (H*64)%128==0");
        }
        flash_attn_sm120f_fp8_fwd_kernel<2><<<grid, 128, 0, ctx.stream>>>(
            Q_fp8, K_fp8, V_fp8_T, q_scales, k_scales, v_scales, text_mask, nullptr, nullptr,
            O_mxfp8_opt, sf_mxfp8_opt, B, N_tot, L, H, num_tiles, softmax_scale_log2);
    } else if (out_amax_opt != nullptr) {
        flash_attn_sm120f_fp8_fwd_kernel<1><<<grid, 128, 0, ctx.stream>>>(
            Q_fp8, K_fp8, V_fp8_T, q_scales, k_scales, v_scales, text_mask, O_bf16_opt,
            out_amax_opt, nullptr, nullptr, B, N_tot, L, H, num_tiles, softmax_scale_log2);
    } else {
        flash_attn_sm120f_fp8_fwd_kernel<0><<<grid, 128, 0, ctx.stream>>>(
            Q_fp8, K_fp8, V_fp8_T, q_scales, k_scales, v_scales, text_mask, O_bf16_opt, nullptr,
            nullptr, nullptr, B, N_tot, L, H, num_tiles, softmax_scale_log2);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void flash_attn_sm120f_bwd(CudaContext& ctx, const bf16* Q, const bf16* K, const bf16* V,
                           const bf16* O, const bf16* dO, const float* lse,
                           const uint8_t* text_mask, bf16* dQ, bf16* dK, bf16* dV, int B,
                           int N_tot, int L, int H, int d_head, float softmax_scale) {
    if (d_head != FA_D) {
        throw std::invalid_argument("flash_attn_sm120f_bwd requires d_head == 64");
    }
    if (B <= 0 || N_tot <= 0 || H <= 0) return;

    size_t stat_elems = static_cast<size_t>(B) * H * N_tot;
    float* D_vec = ctx.ensure_norm_bwd_scratch(stat_elems);

    int total_rows = B * N_tot * H;
    int pre_blocks = static_cast<int>(ceil_div(static_cast<size_t>(total_rows), 16ULL));
    flash_attn_bwd_precompute_D_kernel<<<pre_blocks, 128, 0, ctx.stream>>>(O, dO, D_vec, B, N_tot,
                                                                           H);
    UDIT_CUDA_CHECK(cudaGetLastError());

    float softmax_scale_log2 = softmax_scale * kLog2E;
    dim3 grid_kv(static_cast<unsigned>(ceil_div(static_cast<size_t>(N_tot), FA_BC)),
                 static_cast<unsigned>(B * H));
    flash_attn_sm120f_bwd_dkv_kernel<<<grid_kv, 128, 0, ctx.stream>>>(
        Q, K, V, dO, lse, D_vec, text_mask, dK, dV, B, N_tot, L, H, softmax_scale,
        softmax_scale_log2);
    UDIT_CUDA_CHECK(cudaGetLastError());

    dim3 grid_q(static_cast<unsigned>(ceil_div(static_cast<size_t>(N_tot), FA_BR)),
                static_cast<unsigned>(B * H));
    flash_attn_sm120f_bwd_dq_kernel<<<grid_q, 128, 0, ctx.stream>>>(
        Q, K, V, dO, lse, D_vec, text_mask, dQ, B, N_tot, L, H, softmax_scale, softmax_scale_log2);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace udit
