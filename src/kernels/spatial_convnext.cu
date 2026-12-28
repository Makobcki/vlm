/**
 * @file spatial_convnext.cu
 * @brief High-throughput Spatial, FLUX.2 latent normalization, SMEM-tiled coalesced
 *        PixelUnshuffle/PixelShuffle (NCHW <-> NHWC & NHWC), SMEM-tiled Depthwise 7x7 Conv2d
 *        (fwd, bwd_data, and single-pass-read bwd_weight), and vectorized 3x3 im2col/col2im,
 *        2x2 patch fold/unfold, concat, and slicing kernels.
 */

#include "udit_kernels.cuh"

#include <algorithm>

namespace udit {

namespace {

inline bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL;
}

inline unsigned pick_bx(int width, unsigned min_bx = 16U, unsigned max_bx = 256U) {
    unsigned bx = min_bx;
    while (bx < static_cast<unsigned>(width) && bx < max_bx) bx <<= 1;
    return bx;
}

// ----------------------------------------------------------------------------
// FLUX.2 128-channel subpixel shift/scale normalization (NCHW [B, C, H_8, W_8])
// ----------------------------------------------------------------------------
__global__ void flux2_latent_norm_vec8_kernel(const bf16* __restrict__ in, bf16* __restrict__ out,
                                              const float* __restrict__ mean_128,
                                              const float* __restrict__ std_128, int B, int C,
                                              int H_8, int W_8, bool inverse) {
    int W_vec = W_8 >> 3;
    int x_vec = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x_vec >= W_vec || y >= H_8) return;

    int total_bc = B * C;
    for (int bc = blockIdx.z; bc < total_bc; bc += gridDim.z) {
        int c = bc % C;
        int c_base = c * 4 + (y & 1) * 2;
        float mu0 = mean_128[c_base];
        float sd0 = std_128[c_base];
        float mu1 = mean_128[c_base + 1];
        float sd1 = std_128[c_base + 1];
        float denom0 = fmaxf(sd0, 1e-6f);
        float denom1 = fmaxf(sd1, 1e-6f);

        size_t off = (static_cast<size_t>(bc) * H_8 + y) * W_8 + (static_cast<size_t>(x_vec) << 3);
        uint4 v = *reinterpret_cast<const uint4*>(in + off);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        bf16 res8[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p2[k]);
            float r0 = inverse ? (f.x * sd0 + mu0) : ((f.x - mu0) / denom0);
            float r1 = inverse ? (f.y * sd1 + mu1) : ((f.y - mu1) / denom1);
            res8[2 * k] = __float2bfloat16(r0);
            res8[2 * k + 1] = __float2bfloat16(r1);
        }
        uint4 packed;
        std::memcpy(&packed, res8, sizeof(packed));
        *reinterpret_cast<uint4*>(out + off) = packed;
    }
}

__global__ void flux2_latent_norm_scalar_kernel(const bf16* __restrict__ in, bf16* __restrict__ out,
                                                const float* __restrict__ mean_128,
                                                const float* __restrict__ std_128, int B, int C,
                                                int H_8, int W_8, bool inverse) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_8 || y >= H_8) return;

    int total_bc = B * C;
    for (int bc = blockIdx.z; bc < total_bc; bc += gridDim.z) {
        int c = bc % C;
        int c128 = c * 4 + (y & 1) * 2 + (x & 1);
        float mu = mean_128[c128];
        float sd = std_128[c128];
        size_t off = (static_cast<size_t>(bc) * H_8 + y) * W_8 + x;
        float v = __bfloat162float(in[off]);
        float res = inverse ? (v * sd + mu) : ((v - mu) / fmaxf(sd, 1e-6f));
        out[off] = __float2bfloat16(res);
    }
}

// ----------------------------------------------------------------------------
// SMEM-tiled coalesced PixelUnshuffle(2) NCHW <-> NHWC (zero bank conflicts)
// Tile: 16 channels x 16 output W_16 pixels (32 input W_8 pixels) x 1 H_16 row
// ----------------------------------------------------------------------------
__global__ void pixel_unshuffle2_nchw_to_nhwc_fwd_kernel(const bf16* __restrict__ in_nchw,
                                                         bf16* __restrict__ out_nhwc, int B, int C,
                                                         int H_8, int W_8) {
    // 66 BF16s = 132B = 33 4-byte banks -> gcd(33, 32) = 1 (0 bank conflicts on both axes)
    __shared__ bf16 tile[16][66];

    int H_16 = H_8 >> 1;
    int W_16 = W_8 >> 1;
    int C_out = C * 4;

    int c0 = blockIdx.x * 16;
    int wx0 = blockIdx.y * 16;
    int tid = threadIdx.x;  // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int total_bh = B * H_16;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H_16;
        int hy = bh - b * H_16;

        // 1. Coalesced read from NCHW along W_8 (32 lanes = 32 contiguous BF16s)
        int lwx_in = lane >> 1;
        int dx = lane & 1;
        int x = (wx0 << 1) + lane;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int row_cdy = step * 8 + warp_id;  // 0..31
            int lc = row_cdy >> 1;             // 0..15
            int dy = row_cdy & 1;              // 0..1
            int c = c0 + lc;
            if (c < C && x < W_8) {
                size_t in_off =
                    ((static_cast<size_t>(b) * C + c) * H_8 + (hy * 2 + dy)) * W_8 + x;
                tile[lwx_in][lc * 4 + dy * 2 + dx] = in_nchw[in_off];
            }
        }
        __syncthreads();

        // 2. Coalesced write to NHWC along C_out (32 lanes = 32 contiguous BF16s)
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = step * 256 + tid;
            int lwx = idx >> 6;  // 0..15
            int lco = idx & 63;  // 0..63
            int wx = wx0 + lwx;
            int co = c0 * 4 + lco;
            if (wx < W_16 && co < C_out) {
                size_t out_off =
                    ((static_cast<size_t>(b) * H_16 + hy) * W_16 + wx) * C_out + co;
                out_nhwc[out_off] = tile[lwx][lco];
            }
        }
        if (bh + static_cast<int>(gridDim.z) < total_bh) __syncthreads();
    }
}

__global__ void pixel_unshuffle2_nchw_to_nhwc_bwd_kernel(const bf16* __restrict__ dout_nhwc,
                                                         bf16* __restrict__ din_nchw, int B, int C,
                                                         int H_8, int W_8) {
    __shared__ bf16 tile[16][66];

    int H_16 = H_8 >> 1;
    int W_16 = W_8 >> 1;
    int C_out = C * 4;

    int c0 = blockIdx.x * 16;
    int wx0 = blockIdx.y * 16;
    int tid = threadIdx.x;  // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int total_bh = B * H_16;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H_16;
        int hy = bh - b * H_16;

        // 1. Coalesced read from NHWC along C_out
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = step * 256 + tid;
            int lwx = idx >> 6;  // 0..15
            int lco = idx & 63;  // 0..63
            int wx = wx0 + lwx;
            int co = c0 * 4 + lco;
            if (wx < W_16 && co < C_out) {
                size_t in_off =
                    ((static_cast<size_t>(b) * H_16 + hy) * W_16 + wx) * C_out + co;
                tile[lwx][lco] = dout_nhwc[in_off];
            }
        }
        __syncthreads();

        // 2. Coalesced write to NCHW along W_8
        int lwx_out = lane >> 1;
        int dx = lane & 1;
        int x = (wx0 << 1) + lane;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int row_cdy = step * 8 + warp_id;  // 0..31
            int lc = row_cdy >> 1;             // 0..15
            int dy = row_cdy & 1;              // 0..1
            int c = c0 + lc;
            if (c < C && x < W_8) {
                size_t out_off =
                    ((static_cast<size_t>(b) * C + c) * H_8 + (hy * 2 + dy)) * W_8 + x;
                din_nchw[out_off] = tile[lwx_out][lc * 4 + dy * 2 + dx];
            }
        }
        if (bh + static_cast<int>(gridDim.z) < total_bh) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Vectorized PixelShuffle(2) NHWC <-> NHWC (uint4 de-interleave / interleave)
// ----------------------------------------------------------------------------
__global__ void pixel_shuffle2_nhwc_fwd_vec8_kernel(const bf16* __restrict__ in_nhwc,
                                                    bf16* __restrict__ out_nhwc, int B, int C_out,
                                                    int H_in, int W_in) {
    int C_out_vec = C_out >> 3;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    int wi = blockIdx.y * blockDim.y + threadIdx.y;
    if (cv >= C_out_vec || wi >= W_in) return;

    int H_out = H_in << 1;
    int W_out = W_in << 1;
    int C_in = C_out << 2;
    int c_out_base = cv << 3;
    int c_in_base = cv << 5;  // 32 contiguous BF16s = 4 uint4s

    int total_bh = B * H_in;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H_in;
        int hi = bh - b * H_in;

        const uint4* in_ptr = reinterpret_cast<const uint4*>(
            in_nhwc + ((static_cast<size_t>(b) * H_in + hi) * W_in + wi) * C_in + c_in_base);
        bf16 in32[32];
        uint4 v0 = in_ptr[0];
        uint4 v1 = in_ptr[1];
        uint4 v2 = in_ptr[2];
        uint4 v3 = in_ptr[3];
        std::memcpy(in32 + 0, &v0, 16);
        std::memcpy(in32 + 8, &v1, 16);
        std::memcpy(in32 + 16, &v2, 16);
        std::memcpy(in32 + 24, &v3, 16);

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            bf16 out8[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                out8[c] = in32[c * 4 + sub];
            }
            uint4 packed;
            std::memcpy(&packed, out8, 16);
            int y = (hi << 1) + (sub >> 1);
            int x = (wi << 1) + (sub & 1);
            size_t out_off = ((static_cast<size_t>(b) * H_out + y) * W_out + x) * C_out +
                             c_out_base;
            *reinterpret_cast<uint4*>(out_nhwc + out_off) = packed;
        }
    }
}

__global__ void pixel_shuffle2_nhwc_bwd_vec8_kernel(const bf16* __restrict__ dout_nhwc,
                                                    bf16* __restrict__ din_nhwc, int B, int C_out,
                                                    int H_in, int W_in) {
    int C_out_vec = C_out >> 3;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    int wi = blockIdx.y * blockDim.y + threadIdx.y;
    if (cv >= C_out_vec || wi >= W_in) return;

    int H_out = H_in << 1;
    int W_out = W_in << 1;
    int C_in = C_out << 2;
    int c_out_base = cv << 3;
    int c_in_base = cv << 5;

    int total_bh = B * H_in;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H_in;
        int hi = bh - b * H_in;

        bf16 sub4[4][8];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int y = (hi << 1) + (sub >> 1);
            int x = (wi << 1) + (sub & 1);
            size_t out_off = ((static_cast<size_t>(b) * H_out + y) * W_out + x) * C_out +
                             c_out_base;
            uint4 v = *reinterpret_cast<const uint4*>(dout_nhwc + out_off);
            std::memcpy(sub4[sub], &v, 16);
        }

        bf16 in32[32];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                in32[c * 4 + sub] = sub4[sub][c];
            }
        }

        uint4* din_ptr = reinterpret_cast<uint4*>(
            din_nhwc + ((static_cast<size_t>(b) * H_in + hi) * W_in + wi) * C_in + c_in_base);
        uint4 v0, v1, v2, v3;
        std::memcpy(&v0, in32 + 0, 16);
        std::memcpy(&v1, in32 + 8, 16);
        std::memcpy(&v2, in32 + 16, 16);
        std::memcpy(&v3, in32 + 24, 16);
        din_ptr[0] = v0;
        din_ptr[1] = v1;
        din_ptr[2] = v2;
        din_ptr[3] = v3;
    }
}

__global__ void pixel_shuffle2_nhwc_scalar_kernel(const bf16* __restrict__ src,
                                                  bf16* __restrict__ dst, int B, int C_out,
                                                  int H_in, int W_in, bool is_bwd) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y * blockDim.y + threadIdx.y;
    int H_out = H_in << 1;
    int W_out = W_in << 1;
    int C_in = C_out << 2;
    if (c >= C_out || x >= W_out) return;

    int total_by = B * H_out;
    for (int by = blockIdx.z; by < total_by; by += gridDim.z) {
        int b = by / H_out;
        int y = by - b * H_out;
        int hi = y >> 1;
        int wi = x >> 1;
        int ci = c * 4 + (y & 1) * 2 + (x & 1);
        size_t out_off = ((static_cast<size_t>(b) * H_out + y) * W_out + x) * C_out + c;
        size_t in_off = ((static_cast<size_t>(b) * H_in + hi) * W_in + wi) * C_in + ci;
        if (is_bwd) {
            dst[in_off] = src[out_off];
        } else {
            dst[out_off] = src[in_off];
        }
    }
}

// ----------------------------------------------------------------------------
// SMEM-tiled Depthwise 7x7 Conv2d in NHWC (external weight layout [C, 49])
//   - Fwd & Bwd Data: (TILE_H=8, TILE_W=8, TILE_C=32), 256 threads (32x8),
//     vectorized uint4 halo load into SMEM + transposed FP32 weight tile +
//     register-blocked row_x[14] & acc[8]. Eliminates 49x global reads!
//   - Bwd Weight: (TILE_H=8, TILE_W=8, TILE_C=32), 224 threads (32x7, 1 warp/ky),
//     reads x & dy ONCE into SMEM, coalesced atomicAdd to [49, C] FP32 scratch,
//     then accumulates into bf16 dw[C, 49].
// ----------------------------------------------------------------------------
template <bool IS_BWD_DATA, bool VEC8_IN>
__global__ void dwconv7x7_nhwc_tiled_kernel(const bf16* __restrict__ in,
                                            const bf16* __restrict__ w, bf16* __restrict__ out,
                                            int B, int H, int W, int C) {
    __shared__ alignas(16) bf16 s_in[14][14][32];
    __shared__ float s_w[49][32];

    int tc = threadIdx.x;  // 0..31
    int ty = threadIdx.y;  // 0..7
    int tid = ty * 32 + tc;

    int c0 = blockIdx.x * 32;
    int tile_x0 = blockIdx.y * 8;
    int tiles_h = (H + 7) >> 3;
    int total_bh_tiles = B * tiles_h;

    // 1. Coalesced cooperative load of w[c0..c0+31, 0..48] into transposed s_w[49][32]
    //    (stride-1 along k in global memory; reversed 48-k for bwd_data)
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

        // 2. Cooperative load of 14x14x32 input halo tile into SMEM (zero-padded OOB)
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

        // 3. Register-blocked 7x7 convolution for 8 output pixels (ox=0..7) per thread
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
                    out[row_base + static_cast<size_t>(px) * C] = __float2bfloat16(acc[ox]);
                }
            }
        }

        if (bz + static_cast<int>(gridDim.z) < total_bh_tiles) __syncthreads();
    }
}

/**
 * @brief High-occupancy BF16x2 8x16x32 Depthwise 7x7 Conv2d (fwd & bwd_data) for NHWC.
 *        TILE_H=8, TILE_W=16, TILE_C=32 (16 bf162 pairs), Block (32, 8) = 256 threads,
 *        FP32 transposed weight tile s_w[49][16] float2 + reduced halo over-read (2.41x vs 3.06x).
 */
template <bool IS_BWD_DATA>
__global__ void __launch_bounds__(256, 3)
    dwconv7x7_nhwc_t8x16_c32_kernel(const bf16* __restrict__ in, const bf16* __restrict__ w,
                                    bf16* __restrict__ out, int B, int H, int W, int C) {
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
                    *reinterpret_cast<__nv_bfloat162*>(
                        out + row_base + static_cast<size_t>(px) * C) =
                        __floats2bfloat162_rn(accx[ox], accy[ox]);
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

    int tc = threadIdx.x;  // 0..31 -> channel offset
    int ky = threadIdx.y;  // 0..6  -> filter row owned by this warp
    int tid = ky * 32 + tc;  // 0..223

    int c0 = blockIdx.x * 32;
    int tile_x0 = blockIdx.y * 8;
    int tiles_h = (H + 7) >> 3;
    int total_bh_tiles = B * tiles_h;

    float acc[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int bz = blockIdx.z; bz < total_bh_tiles; bz += gridDim.z) {
        int b = bz / tiles_h;
        int tile_y0 = (bz - b * tiles_h) * 8;

        // 1. Cooperative load of x halo [14][14][32] and dy tile [8][8][32] ONCE per CTA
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

        // 2. Register-blocked accumulation for all 7 taps kx=0..6 of filter row ky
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

    // 3. Single coalesced atomicAdd per CTA per tap into [49, C] FP32 scratch
    int c = c0 + tc;
    if (c < C) {
#pragma unroll
        for (int kx = 0; kx < 7; ++kx) {
            int k = ky * 7 + kx;
            atomicAdd(scratch_k_c + static_cast<size_t>(k) * C + c, acc[kx]);
        }
    }
}

__global__ void dwconv7x7_add_f32_to_bf16_kernel(const float* __restrict__ scratch_k_c,
                                                 bf16* __restrict__ dw, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * 49;
    if (idx >= total) return;
    int c = idx / 49;
    int k = idx - c * 49;
    float v = __bfloat162float(dw[idx]) + scratch_k_c[static_cast<size_t>(k) * C + c];
    dw[idx] = __float2bfloat16(v);
}

// ----------------------------------------------------------------------------
// Vectorized 3x3 im2col / col2im in NHWC (3D grid, uint4 loads/stores)
// ----------------------------------------------------------------------------
__global__ void im2col_3x3_nhwc_vec8_kernel(const bf16* __restrict__ x, bf16* __restrict__ cols,
                                            int B, int H, int W, int C) {
    int C_vec = C >> 3;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    int px = blockIdx.y * blockDim.y + threadIdx.y;
    if (cv >= C_vec || px >= W) return;

    size_t col_stride = static_cast<size_t>(9) * C;
    int c_off = cv << 3;
    uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    int total_bh = B * H;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H;
        int py = bh - b * H;
        size_t out_pix_base = (static_cast<size_t>(bh) * W + px) * col_stride + c_off;

#pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = py + ky;
            bool y_ok = (iy >= 0 && iy < H);
            size_t in_row_base =
                y_ok ? ((static_cast<size_t>(b) * H + static_cast<size_t>(iy)) * W * C + c_off) : 0;
#pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                int ix = px + kx;
                int k = (ky + 1) * 3 + (kx + 1);
                uint4 val = zero4;
                if (y_ok && ix >= 0 && ix < W) {
                    val = *reinterpret_cast<const uint4*>(x + in_row_base +
                                                          static_cast<size_t>(ix) * C);
                }
                *reinterpret_cast<uint4*>(cols + out_pix_base + static_cast<size_t>(k) * C) = val;
            }
        }
    }
}

__global__ void im2col_3x3_nhwc_scalar_kernel(const bf16* __restrict__ x, bf16* __restrict__ cols,
                                              int B, int H, int W, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int px = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || px >= W) return;

    size_t col_stride = static_cast<size_t>(9) * C;
    bf16 zero = __float2bfloat16(0.0f);

    int total_bh = B * H;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H;
        int py = bh - b * H;
        size_t out_pix_base = (static_cast<size_t>(bh) * W + px) * col_stride + c;
#pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = py + ky;
            bool y_ok = (iy >= 0 && iy < H);
            size_t in_row_base =
                y_ok ? ((static_cast<size_t>(b) * H + static_cast<size_t>(iy)) * W * C + c) : 0;
#pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                int ix = px + kx;
                int k = (ky + 1) * 3 + (kx + 1);
                bf16 val = (y_ok && ix >= 0 && ix < W)
                               ? x[in_row_base + static_cast<size_t>(ix) * C]
                               : zero;
                cols[out_pix_base + static_cast<size_t>(k) * C] = val;
            }
        }
    }
}

__global__ void col2im_3x3_nhwc_vec8_kernel(const bf16* __restrict__ dcols, bf16* __restrict__ dx,
                                            int B, int H, int W, int C) {
    int C_vec = C >> 3;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    int ix = blockIdx.y * blockDim.y + threadIdx.y;
    if (cv >= C_vec || ix >= W) return;

    size_t col_stride = static_cast<size_t>(9) * C;
    int c_off = cv << 3;

    int total_bh = B * H;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H;
        int iy = bh - b * H;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int py = iy - ky;
            if (py < 0 || py >= H) continue;
            size_t row_base = (static_cast<size_t>(b) * H + py) * W * col_stride + c_off;
#pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                int px = ix - kx;
                if (px < 0 || px >= W) continue;
                int k = (ky + 1) * 3 + (kx + 1);
                uint4 v = *reinterpret_cast<const uint4*>(
                    dcols + row_base + static_cast<size_t>(px) * col_stride +
                    static_cast<size_t>(k) * C);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p2[j]);
                    acc[2 * j] += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }

        bf16 out8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) out8[i] = __float2bfloat16(acc[i]);
        uint4 packed;
        std::memcpy(&packed, out8, sizeof(packed));
        size_t dx_off = (static_cast<size_t>(bh) * W + ix) * C + c_off;
        *reinterpret_cast<uint4*>(dx + dx_off) = packed;
    }
}

__global__ void col2im_3x3_nhwc_scalar_kernel(const bf16* __restrict__ dcols, bf16* __restrict__ dx,
                                              int B, int H, int W, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int ix = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || ix >= W) return;

    size_t col_stride = static_cast<size_t>(9) * C;
    int total_bh = B * H;
    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H;
        int iy = bh - b * H;
        float acc = 0.0f;
#pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int py = iy - ky;
            if (py < 0 || py >= H) continue;
#pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                int px = ix - kx;
                if (px < 0 || px >= W) continue;
                int k = (ky + 1) * 3 + (kx + 1);
                size_t col_off = (((static_cast<size_t>(b) * H + py) * W + px) * col_stride) +
                                 static_cast<size_t>(k) * C + c;
                acc += __bfloat162float(dcols[col_off]);
            }
        }
        dx[(static_cast<size_t>(bh) * W + ix) * C + c] = __float2bfloat16(acc);
    }
}

// ----------------------------------------------------------------------------
// Vectorized 2x2 stride-2 patch fold / unfold in NHWC (3D grid, uint4)
// ----------------------------------------------------------------------------
template <bool IS_UNFOLD>
__global__ void patch2x2_nhwc_vec8_kernel(const bf16* __restrict__ src, bf16* __restrict__ dst,
                                          int B, int H_16, int W_16, int C) {
    int H_32 = H_16 >> 1;
    int W_32 = W_16 >> 1;
    int C_vec = C >> 3;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    int wx = blockIdx.y * blockDim.y + threadIdx.y;
    if (cv >= C_vec || wx >= W_32) return;

    int c_off = cv << 3;
    size_t P = static_cast<size_t>(C) * 4;
    int total_bh = B * H_32;

    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H_32;
        int hy = bh - b * H_32;
        size_t patch_base = (static_cast<size_t>(bh) * W_32 + wx) * P + c_off;

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int dy = sub >> 1;
            int dx = sub & 1;
            size_t img_off =
                (((static_cast<size_t>(b) * H_16 + (hy * 2 + dy)) * W_16 + (wx * 2 + dx)) * C) +
                c_off;
            size_t p_off = patch_base + static_cast<size_t>(sub) * C;
            if constexpr (IS_UNFOLD) {
                *reinterpret_cast<uint4*>(dst + img_off) =
                    *reinterpret_cast<const uint4*>(src + p_off);
            } else {
                *reinterpret_cast<uint4*>(dst + p_off) =
                    *reinterpret_cast<const uint4*>(src + img_off);
            }
        }
    }
}

template <bool IS_UNFOLD>
__global__ void patch2x2_nhwc_scalar_kernel(const bf16* __restrict__ src, bf16* __restrict__ dst,
                                            int B, int H_16, int W_16, int C) {
    int H_32 = H_16 >> 1;
    int W_32 = W_16 >> 1;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int wx = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || wx >= W_32) return;

    size_t P = static_cast<size_t>(C) * 4;
    int total_bh = B * H_32;

    for (int bh = blockIdx.z; bh < total_bh; bh += gridDim.z) {
        int b = bh / H_32;
        int hy = bh - b * H_32;
        size_t patch_base = (static_cast<size_t>(bh) * W_32 + wx) * P + c;

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int dy = sub >> 1;
            int dx = sub & 1;
            size_t img_off =
                (((static_cast<size_t>(b) * H_16 + (hy * 2 + dy)) * W_16 + (wx * 2 + dx)) * C) + c;
            size_t p_off = patch_base + static_cast<size_t>(sub) * C;
            if constexpr (IS_UNFOLD) {
                dst[img_off] = src[p_off];
            } else {
                dst[p_off] = src[img_off];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Vectorized Concat / Slice helpers (2D/3D grids, uint4)
// ----------------------------------------------------------------------------
__global__ void concat_channels_fwd_vec8_kernel(const bf16* __restrict__ a,
                                                const bf16* __restrict__ b, bf16* __restrict__ out,
                                                int rows, int C_a, int C_b) {
    int ca_vec = C_a >> 3;
    int cb_vec = C_b >> 3;
    int tot_vec = ca_vec + cb_vec;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    if (cv >= tot_vec) return;

    int row_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int r = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         r < rows; r += row_stride) {
        uint4 val = (cv < ca_vec)
                        ? reinterpret_cast<const uint4*>(a + static_cast<size_t>(r) * C_a)[cv]
                        : reinterpret_cast<const uint4*>(b + static_cast<size_t>(r) * C_b)[cv - ca_vec];
        reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * (C_a + C_b))[cv] = val;
    }
}

__global__ void concat_channels_fwd_scalar_kernel(const bf16* __restrict__ a,
                                                  const bf16* __restrict__ b,
                                                  bf16* __restrict__ out, int rows, int C_a,
                                                  int C_b) {
    int C_tot = C_a + C_b;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_tot) return;

    int row_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int r = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         r < rows; r += row_stride) {
        out[static_cast<size_t>(r) * C_tot + c] = (c < C_a)
                                                      ? a[static_cast<size_t>(r) * C_a + c]
                                                      : b[static_cast<size_t>(r) * C_b + (c - C_a)];
    }
}

__global__ void concat_channels_bwd_vec8_kernel(const bf16* __restrict__ dout,
                                                bf16* __restrict__ da, bf16* __restrict__ db,
                                                int rows, int C_a, int C_b) {
    int ca_vec = C_a >> 3;
    int cb_vec = C_b >> 3;
    int tot_vec = ca_vec + cb_vec;
    int cv = blockIdx.x * blockDim.x + threadIdx.x;
    if (cv >= tot_vec) return;

    int row_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int r = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         r < rows; r += row_stride) {
        uint4 val =
            reinterpret_cast<const uint4*>(dout + static_cast<size_t>(r) * (C_a + C_b))[cv];
        if (cv < ca_vec) {
            reinterpret_cast<uint4*>(da + static_cast<size_t>(r) * C_a)[cv] = val;
        } else {
            reinterpret_cast<uint4*>(db + static_cast<size_t>(r) * C_b)[cv - ca_vec] = val;
        }
    }
}

__global__ void concat_channels_bwd_scalar_kernel(const bf16* __restrict__ dout,
                                                  bf16* __restrict__ da, bf16* __restrict__ db,
                                                  int rows, int C_a, int C_b) {
    int C_tot = C_a + C_b;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_tot) return;

    int row_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int r = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         r < rows; r += row_stride) {
        bf16 v = dout[static_cast<size_t>(r) * C_tot + c];
        if (c < C_a) {
            da[static_cast<size_t>(r) * C_a + c] = v;
        } else {
            db[static_cast<size_t>(r) * C_b + (c - C_a)] = v;
        }
    }
}

__global__ void concat_seq_fwd_vec8_kernel(const bf16* __restrict__ txt,
                                           const bf16* __restrict__ img, bf16* __restrict__ z,
                                           int B, int L, int N_img, int D) {
    int D_vec = D >> 3;
    int N_tot = L + N_img;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    if (dv >= D_vec) return;

    int b = blockIdx.z;
    if (b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_tot; n += n_stride) {
        uint4 val = (n < L)
                        ? reinterpret_cast<const uint4*>(
                              txt + (static_cast<size_t>(b) * L + n) * D)[dv]
                        : reinterpret_cast<const uint4*>(
                              img + (static_cast<size_t>(b) * N_img + (n - L)) * D)[dv];
        reinterpret_cast<uint4*>(z + (static_cast<size_t>(b) * N_tot + n) * D)[dv] = val;
    }
}

__global__ void concat_seq_fwd_scalar_kernel(const bf16* __restrict__ txt,
                                             const bf16* __restrict__ img, bf16* __restrict__ z,
                                             int B, int L, int N_img, int D) {
    int N_tot = L + N_img;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (d >= D || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_tot; n += n_stride) {
        z[(static_cast<size_t>(b) * N_tot + n) * D + d] =
            (n < L) ? txt[(static_cast<size_t>(b) * L + n) * D + d]
                    : img[(static_cast<size_t>(b) * N_img + (n - L)) * D + d];
    }
}

__global__ void concat_seq_bwd_vec8_kernel(const bf16* __restrict__ dz, bf16* __restrict__ dtxt,
                                           bf16* __restrict__ dimg, int B, int L, int N_img,
                                           int D) {
    int D_vec = D >> 3;
    int N_tot = L + N_img;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (dv >= D_vec || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_tot; n += n_stride) {
        uint4 val =
            reinterpret_cast<const uint4*>(dz + (static_cast<size_t>(b) * N_tot + n) * D)[dv];
        if (n < L) {
            reinterpret_cast<uint4*>(dtxt + (static_cast<size_t>(b) * L + n) * D)[dv] = val;
        } else {
            reinterpret_cast<uint4*>(dimg + (static_cast<size_t>(b) * N_img + (n - L)) * D)[dv] =
                val;
        }
    }
}

__global__ void concat_seq_bwd_scalar_kernel(const bf16* __restrict__ dz, bf16* __restrict__ dtxt,
                                             bf16* __restrict__ dimg, int B, int L, int N_img,
                                             int D) {
    int N_tot = L + N_img;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (d >= D || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_tot; n += n_stride) {
        bf16 v = dz[(static_cast<size_t>(b) * N_tot + n) * D + d];
        if (n < L) {
            dtxt[(static_cast<size_t>(b) * L + n) * D + d] = v;
        } else {
            dimg[(static_cast<size_t>(b) * N_img + (n - L)) * D + d] = v;
        }
    }
}

__global__ void slice_visual_fwd_vec8_kernel(const bf16* __restrict__ z, bf16* __restrict__ img,
                                             int B, int L, int N_img, int D) {
    int D_vec = D >> 3;
    int N_tot = L + N_img;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (dv >= D_vec || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_img; n += n_stride) {
        reinterpret_cast<uint4*>(img + (static_cast<size_t>(b) * N_img + n) * D)[dv] =
            reinterpret_cast<const uint4*>(z + (static_cast<size_t>(b) * N_tot + L + n) * D)[dv];
    }
}

__global__ void slice_visual_fwd_scalar_kernel(const bf16* __restrict__ z, bf16* __restrict__ img,
                                               int B, int L, int N_img, int D) {
    int N_tot = L + N_img;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (d >= D || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_img; n += n_stride) {
        img[(static_cast<size_t>(b) * N_img + n) * D + d] =
            z[(static_cast<size_t>(b) * N_tot + L + n) * D + d];
    }
}

__global__ void slice_visual_bwd_add_vec8_kernel(const bf16* __restrict__ dimg,
                                                 bf16* __restrict__ dz, int B, int L, int N_img,
                                                 int D) {
    int D_vec = D >> 3;
    int N_tot = L + N_img;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (dv >= D_vec || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_img; n += n_stride) {
        uint4* dz_ptr =
            reinterpret_cast<uint4*>(dz + (static_cast<size_t>(b) * N_tot + L + n) * D) + dv;
        uint4 zv = *dz_ptr;
        uint4 iv =
            reinterpret_cast<const uint4*>(dimg + (static_cast<size_t>(b) * N_img + n) * D)[dv];
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
        const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
        bf16 out8[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fz = __bfloat1622float2(zp[k]);
            float2 fi = __bfloat1622float2(ip[k]);
            out8[2 * k] = __float2bfloat16(fz.x + fi.x);
            out8[2 * k + 1] = __float2bfloat16(fz.y + fi.y);
        }
        uint4 packed;
        std::memcpy(&packed, out8, sizeof(packed));
        *dz_ptr = packed;
    }
}

__global__ void slice_visual_bwd_add_scalar_kernel(const bf16* __restrict__ dimg,
                                                   bf16* __restrict__ dz, int B, int L, int N_img,
                                                   int D) {
    int N_tot = L + N_img;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (d >= D || b >= B) return;

    int n_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
    for (int n = blockIdx.y * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
         n < N_img; n += n_stride) {
        size_t z_off = (static_cast<size_t>(b) * N_tot + L + n) * D + d;
        size_t i_off = (static_cast<size_t>(b) * N_img + n) * D + d;
        dz[z_off] = __float2bfloat16(__bfloat162float(dz[z_off]) + __bfloat162float(dimg[i_off]));
    }
}

}  // namespace

void flux2_latent_norm(CudaContext& ctx, const bf16* in, bf16* out, const float* mean_128,
                       const float* std_128, int B, int C, int H_8, int W_8, bool inverse) {
    if (B <= 0 || C <= 0 || H_8 <= 0 || W_8 <= 0) return;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * C, 65535));
    if (((W_8 & 7) == 0) && is_aligned16(in) && is_aligned16(out)) {
        int W_vec = W_8 >> 3;
        unsigned bx = pick_bx(W_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(W_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(H_8), by)), gz);
        flux2_latent_norm_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(
            in, out, mean_128, std_128, B, C, H_8, W_8, inverse);
    } else {
        unsigned bx = pick_bx(W_8, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(W_8), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(H_8), by)), gz);
        flux2_latent_norm_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(
            in, out, mean_128, std_128, B, C, H_8, W_8, inverse);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void pixel_unshuffle2_nchw_to_nhwc_fwd(CudaContext& ctx, const bf16* in_nchw, bf16* out_nhwc, int B,
                                       int C, int H_8, int W_8) {
    if (B <= 0 || C <= 0 || H_8 <= 0 || W_8 <= 0) return;
    if ((H_8 & 1) != 0 || (W_8 & 1) != 0) {
        throw std::invalid_argument("pixel_unshuffle2_nchw_to_nhwc_fwd requires even H_8 and W_8");
    }
    int H_16 = H_8 >> 1;
    int W_16 = W_8 >> 1;
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 16ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(W_16), 16ULL)),
              static_cast<unsigned>(std::min<int>(B * H_16, 65535)));
    pixel_unshuffle2_nchw_to_nhwc_fwd_kernel<<<grid, 256, 0, ctx.stream>>>(in_nchw, out_nhwc, B, C,
                                                                           H_8, W_8);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void pixel_unshuffle2_nchw_to_nhwc_bwd(CudaContext& ctx, const bf16* dout_nhwc, bf16* din_nchw,
                                       int B, int C, int H_8, int W_8) {
    if (B <= 0 || C <= 0 || H_8 <= 0 || W_8 <= 0) return;
    if ((H_8 & 1) != 0 || (W_8 & 1) != 0) {
        throw std::invalid_argument("pixel_unshuffle2_nchw_to_nhwc_bwd requires even H_8 and W_8");
    }
    int H_16 = H_8 >> 1;
    int W_16 = W_8 >> 1;
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 16ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(W_16), 16ULL)),
              static_cast<unsigned>(std::min<int>(B * H_16, 65535)));
    pixel_unshuffle2_nchw_to_nhwc_bwd_kernel<<<grid, 256, 0, ctx.stream>>>(dout_nhwc, din_nchw, B,
                                                                           C, H_8, W_8);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle2_nhwc_to_nchw_fwd(CudaContext& ctx, const bf16* in_nhwc, bf16* out_nchw, int B,
                                     int C_out, int H_16, int W_16) {
    // Exact inverse of pixel_unshuffle2_nchw_to_nhwc_fwd (same tiled transpose as its backward)
    pixel_unshuffle2_nchw_to_nhwc_bwd(ctx, in_nhwc, out_nchw, B, C_out, H_16 * 2, W_16 * 2);
}

void pixel_shuffle2_nhwc_to_nchw_bwd(CudaContext& ctx, const bf16* dout_nchw, bf16* din_nhwc, int B,
                                     int C_out, int H_16, int W_16) {
    pixel_unshuffle2_nchw_to_nhwc_fwd(ctx, dout_nchw, din_nhwc, B, C_out, H_16 * 2, W_16 * 2);
}

void pixel_shuffle2_nhwc_fwd(CudaContext& ctx, const bf16* in_nhwc, bf16* out_nhwc, int B,
                             int C_out, int H_in, int W_in) {
    if (B <= 0 || C_out <= 0 || H_in <= 0 || W_in <= 0) return;
    if (((C_out & 7) == 0) && is_aligned16(in_nhwc) && is_aligned16(out_nhwc)) {
        int C_vec = C_out >> 3;
        unsigned bx = pick_bx(C_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_in), by)),
                  static_cast<unsigned>(std::min<int>(B * H_in, 65535)));
        pixel_shuffle2_nhwc_fwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(
            in_nhwc, out_nhwc, B, C_out, H_in, W_in);
    } else {
        int H_out = H_in << 1;
        int W_out = W_in << 1;
        unsigned bx = pick_bx(C_out, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_out), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_out), by)),
                  static_cast<unsigned>(std::min<int>(B * H_out, 65535)));
        pixel_shuffle2_nhwc_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(
            in_nhwc, out_nhwc, B, C_out, H_in, W_in, false);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle2_nhwc_bwd(CudaContext& ctx, const bf16* dout_nhwc, bf16* din_nhwc, int B,
                             int C_out, int H_in, int W_in) {
    if (B <= 0 || C_out <= 0 || H_in <= 0 || W_in <= 0) return;
    if (((C_out & 7) == 0) && is_aligned16(dout_nhwc) && is_aligned16(din_nhwc)) {
        int C_vec = C_out >> 3;
        unsigned bx = pick_bx(C_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_in), by)),
                  static_cast<unsigned>(std::min<int>(B * H_in, 65535)));
        pixel_shuffle2_nhwc_bwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(
            dout_nhwc, din_nhwc, B, C_out, H_in, W_in);
    } else {
        int H_out = H_in << 1;
        int W_out = W_in << 1;
        unsigned bx = pick_bx(C_out, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_out), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_out), by)),
                  static_cast<unsigned>(std::min<int>(B * H_out, 65535)));
        pixel_shuffle2_nhwc_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(
            dout_nhwc, din_nhwc, B, C_out, H_in, W_in, true);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void depthwise_conv7x7_nhwc_fwd(CudaContext& ctx, const bf16* x, const bf16* w, bf16* y, int B,
                                int H, int W, int C) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return;
    int tiles_h = (H + 7) >> 3;
    if ((C % 32 == 0) && is_aligned16(x) && is_aligned16(y)) {
        dim3 grid(static_cast<unsigned>(C / 32),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W), 16ULL)),
                  static_cast<unsigned>(std::min<int>(B * tiles_h, 65535)));
        dim3 blk(32, 8);
        dwconv7x7_nhwc_t8x16_c32_kernel<false><<<grid, blk, 0, ctx.stream>>>(x, w, y, B, H, W, C);
        UDIT_CUDA_CHECK(cudaGetLastError());
        return;
    }
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 32ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(W), 8ULL)),
              static_cast<unsigned>(std::min<int>(B * tiles_h, 65535)));
    dim3 blk(32, 8);
    if (((C & 7) == 0) && is_aligned16(x)) {
        dwconv7x7_nhwc_tiled_kernel<false, true><<<grid, blk, 0, ctx.stream>>>(x, w, y, B, H, W, C);
    } else {
        dwconv7x7_nhwc_tiled_kernel<false, false>
            <<<grid, blk, 0, ctx.stream>>>(x, w, y, B, H, W, C);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void depthwise_conv7x7_nhwc_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, const bf16* w,
                                bf16* dx, bf16* dw, int B, int H, int W, int C) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return;
    int tiles_h = (H + 7) >> 3;
    dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), 32ULL)),
              static_cast<unsigned>(ceil_div(static_cast<size_t>(W), 8ULL)),
              static_cast<unsigned>(std::min<int>(B * tiles_h, 65535)));

    if (dx != nullptr) {
        if ((C % 32 == 0) && is_aligned16(dy) && is_aligned16(dx)) {
            dim3 grid_dx(static_cast<unsigned>(C / 32),
                         static_cast<unsigned>(ceil_div(static_cast<size_t>(W), 16ULL)),
                         static_cast<unsigned>(std::min<int>(B * tiles_h, 65535)));
            dim3 blk(32, 8);
            dwconv7x7_nhwc_t8x16_c32_kernel<true>
                <<<grid_dx, blk, 0, ctx.stream>>>(dy, w, dx, B, H, W, C);
        } else {
            dim3 blk(32, 8);
            if (((C & 7) == 0) && is_aligned16(dy)) {
                dwconv7x7_nhwc_tiled_kernel<true, true>
                    <<<grid, blk, 0, ctx.stream>>>(dy, w, dx, B, H, W, C);
            } else {
                dwconv7x7_nhwc_tiled_kernel<true, false>
                    <<<grid, blk, 0, ctx.stream>>>(dy, w, dx, B, H, W, C);
            }
        }
        UDIT_CUDA_CHECK(cudaGetLastError());
    }
    if (dw != nullptr) {
        size_t scratch_elems = static_cast<size_t>(C) * 49ULL;
        float* scratch = ctx.ensure_norm_bwd_scratch(scratch_elems);
        UDIT_CUDA_CHECK(
            cudaMemsetAsync(scratch, 0, scratch_elems * sizeof(float), ctx.stream));
        dim3 blk_w(32, 7);
        if (((C & 7) == 0) && is_aligned16(x) && is_aligned16(dy)) {
            dwconv7x7_nhwc_bwd_weight_tiled_kernel<true>
                <<<grid, blk_w, 0, ctx.stream>>>(dy, x, scratch, B, H, W, C);
        } else {
            dwconv7x7_nhwc_bwd_weight_tiled_kernel<false>
                <<<grid, blk_w, 0, ctx.stream>>>(dy, x, scratch, B, H, W, C);
        }
        UDIT_CUDA_CHECK(cudaGetLastError());
        int fin_blocks = static_cast<int>(ceil_div(scratch_elems, 256ULL));
        dwconv7x7_add_f32_to_bf16_kernel<<<fin_blocks, 256, 0, ctx.stream>>>(scratch, dw, C);
        UDIT_CUDA_CHECK(cudaGetLastError());
    }
}

void im2col_3x3_nhwc(CudaContext& ctx, const bf16* x, bf16* cols, int B, int H, int W, int C) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * H, 65535));
    if (((C & 7) == 0) && is_aligned16(x) && is_aligned16(cols)) {
        int C_vec = C >> 3;
        unsigned bx = pick_bx(C_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W), by)), gz);
        im2col_3x3_nhwc_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(x, cols, B, H, W, C);
    } else {
        unsigned bx = pick_bx(C, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W), by)), gz);
        im2col_3x3_nhwc_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(x, cols, B, H, W, C);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void col2im_3x3_nhwc(CudaContext& ctx, const bf16* dcols, bf16* dx, int B, int H, int W, int C) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * H, 65535));
    if (((C & 7) == 0) && is_aligned16(dcols) && is_aligned16(dx)) {
        int C_vec = C >> 3;
        unsigned bx = pick_bx(C_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W), by)), gz);
        col2im_3x3_nhwc_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dcols, dx, B, H, W, C);
    } else {
        unsigned bx = pick_bx(C, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W), by)), gz);
        col2im_3x3_nhwc_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dcols, dx, B, H, W,
                                                                             C);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void patch2x2_fold_nhwc(CudaContext& ctx, const bf16* x, bf16* patches, int B, int H_16, int W_16,
                        int C) {
    if (B <= 0 || H_16 <= 0 || W_16 <= 0 || C <= 0) return;
    if ((H_16 & 1) != 0 || (W_16 & 1) != 0) {
        throw std::invalid_argument("patch2x2_fold_nhwc requires even H_16 and W_16");
    }
    int H_32 = H_16 >> 1;
    int W_32 = W_16 >> 1;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * H_32, 65535));
    if (((C & 7) == 0) && is_aligned16(x) && is_aligned16(patches)) {
        int C_vec = C >> 3;
        unsigned bx = pick_bx(C_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_32), by)), gz);
        patch2x2_nhwc_vec8_kernel<false>
            <<<grid, dim3(bx, by), 0, ctx.stream>>>(x, patches, B, H_16, W_16, C);
    } else {
        unsigned bx = pick_bx(C, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_32), by)), gz);
        patch2x2_nhwc_scalar_kernel<false>
            <<<grid, dim3(bx, by), 0, ctx.stream>>>(x, patches, B, H_16, W_16, C);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void patch2x2_unfold_nhwc(CudaContext& ctx, const bf16* dpatches, bf16* dx, int B, int H_16,
                          int W_16, int C) {
    if (B <= 0 || H_16 <= 0 || W_16 <= 0 || C <= 0) return;
    if ((H_16 & 1) != 0 || (W_16 & 1) != 0) {
        throw std::invalid_argument("patch2x2_unfold_nhwc requires even H_16 and W_16");
    }
    int H_32 = H_16 >> 1;
    int W_32 = W_16 >> 1;
    unsigned gz = static_cast<unsigned>(std::min<int>(B * H_32, 65535));
    if (((C & 7) == 0) && is_aligned16(dpatches) && is_aligned16(dx)) {
        int C_vec = C >> 3;
        unsigned bx = pick_bx(C_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_vec), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_32), by)), gz);
        patch2x2_nhwc_vec8_kernel<true>
            <<<grid, dim3(bx, by), 0, ctx.stream>>>(dpatches, dx, B, H_16, W_16, C);
    } else {
        unsigned bx = pick_bx(C, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C), bx)),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(W_32), by)), gz);
        patch2x2_nhwc_scalar_kernel<true>
            <<<grid, dim3(bx, by), 0, ctx.stream>>>(dpatches, dx, B, H_16, W_16, C);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void concat_channels_nhwc_fwd(CudaContext& ctx, const bf16* a, const bf16* b, bf16* out, int rows,
                              int C_a, int C_b) {
    int C_tot = C_a + C_b;
    if (rows <= 0 || C_tot <= 0) return;
    if (((C_a & 7) == 0) && ((C_b & 7) == 0) && is_aligned16(a) && is_aligned16(b) &&
        is_aligned16(out)) {
        int tot_vec = C_tot >> 3;
        unsigned bx = pick_bx(tot_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(tot_vec), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL)));
        concat_channels_fwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(a, b, out, rows,
                                                                               C_a, C_b);
    } else {
        unsigned bx = pick_bx(C_tot, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_tot), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL)));
        concat_channels_fwd_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(a, b, out, rows,
                                                                                 C_a, C_b);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void concat_channels_nhwc_bwd(CudaContext& ctx, const bf16* dout, bf16* da, bf16* db, int rows,
                              int C_a, int C_b) {
    int C_tot = C_a + C_b;
    if (rows <= 0 || C_tot <= 0) return;
    if (((C_a & 7) == 0) && ((C_b & 7) == 0) && is_aligned16(dout) && is_aligned16(da) &&
        is_aligned16(db)) {
        int tot_vec = C_tot >> 3;
        unsigned bx = pick_bx(tot_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(tot_vec), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL)));
        concat_channels_bwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dout, da, db, rows,
                                                                               C_a, C_b);
    } else {
        unsigned bx = pick_bx(C_tot, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(C_tot), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(rows), by), 65535ULL)));
        concat_channels_bwd_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dout, da, db, rows,
                                                                                 C_a, C_b);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void concat_seq_fwd(CudaContext& ctx, const bf16* txt, const bf16* img, bf16* z, int B, int L,
                    int N_img, int D) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    if (((D & 7) == 0) && is_aligned16(txt) && is_aligned16(img) && is_aligned16(z)) {
        int D_vec = D >> 3;
        unsigned bx = pick_bx(D_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D_vec), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_tot), by), 65535ULL)),
                  static_cast<unsigned>(B));
        concat_seq_fwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(txt, img, z, B, L, N_img,
                                                                          D);
    } else {
        unsigned bx = pick_bx(D, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_tot), by), 65535ULL)),
                  static_cast<unsigned>(B));
        concat_seq_fwd_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(txt, img, z, B, L,
                                                                            N_img, D);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void concat_seq_bwd(CudaContext& ctx, const bf16* dz, bf16* dtxt, bf16* dimg, int B, int L,
                    int N_img, int D) {
    int N_tot = L + N_img;
    if (B <= 0 || N_tot <= 0 || D <= 0) return;
    if (((D & 7) == 0) && is_aligned16(dz) && is_aligned16(dtxt) && is_aligned16(dimg)) {
        int D_vec = D >> 3;
        unsigned bx = pick_bx(D_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D_vec), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_tot), by), 65535ULL)),
                  static_cast<unsigned>(B));
        concat_seq_bwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dz, dtxt, dimg, B, L,
                                                                          N_img, D);
    } else {
        unsigned bx = pick_bx(D, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_tot), by), 65535ULL)),
                  static_cast<unsigned>(B));
        concat_seq_bwd_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dz, dtxt, dimg, B, L,
                                                                            N_img, D);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void slice_visual_fwd(CudaContext& ctx, const bf16* z, bf16* img, int B, int L, int N_img, int D) {
    if (B <= 0 || N_img <= 0 || D <= 0) return;
    if (((D & 7) == 0) && is_aligned16(z) && is_aligned16(img)) {
        int D_vec = D >> 3;
        unsigned bx = pick_bx(D_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D_vec), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_img), by), 65535ULL)),
                  static_cast<unsigned>(B));
        slice_visual_fwd_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(z, img, B, L, N_img, D);
    } else {
        unsigned bx = pick_bx(D, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_img), by), 65535ULL)),
                  static_cast<unsigned>(B));
        slice_visual_fwd_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(z, img, B, L, N_img,
                                                                              D);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void slice_visual_bwd_add(CudaContext& ctx, const bf16* dimg, bf16* dz, int B, int L, int N_img,
                          int D) {
    if (B <= 0 || N_img <= 0 || D <= 0) return;
    if (((D & 7) == 0) && is_aligned16(dimg) && is_aligned16(dz)) {
        int D_vec = D >> 3;
        unsigned bx = pick_bx(D_vec, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D_vec), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_img), by), 65535ULL)),
                  static_cast<unsigned>(B));
        slice_visual_bwd_add_vec8_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dimg, dz, B, L,
                                                                                N_img, D);
    } else {
        unsigned bx = pick_bx(D, 16U, 256U);
        unsigned by = 256U / bx;
        dim3 grid(static_cast<unsigned>(ceil_div(static_cast<size_t>(D), bx)),
                  static_cast<unsigned>(
                      std::min<size_t>(ceil_div(static_cast<size_t>(N_img), by), 65535ULL)),
                  static_cast<unsigned>(B));
        slice_visual_bwd_add_scalar_kernel<<<grid, dim3(bx, by), 0, ctx.stream>>>(dimg, dz, B, L,
                                                                                  N_img, D);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace udit
