#pragma once

/**
 * @file udit_kernels.cuh
 * @brief CUDA 13.4 / Blackwell sm_120f kernel interface declarations for GEMM (BF16/FP8/MXFP8),
 *        norms, AdaLN-Single, 3D-mRoPE, FlashAttention, spatial ConvNeXt, losses, and optimizers.
 */

#include "udit_common.cuh"
#include "udit_config.h"

namespace udit {

// ============================================================================
// 1. Tensor Core GEMM backends (BF16, Dynamic FP8, Blackwell sm_120f MXFP8)
// ============================================================================

/**
 * @brief Row-major linear forward: Y[M, N] = X[M, K] * W[N, K]^T + bias_opt[N].
 *        weight_cache_override: -1 uses ctx.enable_weight_cache, 0 disables, 1 enables.
 */
void gemm_linear_fwd(CudaContext& ctx, const bf16* X, const bf16* W, const bf16* bias_opt,
                     bf16* Y, int M, int N, int K, PrecisionMode mode,
                     int weight_cache_override = -1);

/**
 * @brief MXFP8 linear forward when activation X is already quantized & 128x4 swizzled
 *        (e.g. produced directly by fused norm/activation+MXFP8 kernels).
 */
void gemm_linear_fwd_mxfp8_prequant(CudaContext& ctx, const fp8_e4m3* X_fp8, const uint8_t* sf_X,
                                    const bf16* W, const bf16* bias_opt, bf16* Y, int M, int N,
                                    int K, int weight_cache_override = -1);

/**
 * @brief FP8_DYNAMIC linear forward when activation X's tensor amax was already computed
 *        into `amax_x_slot` by a preceding fused kernel (skips reduce_amax_bf16_kernel).
 *        Zeroes `next_amax_zero_opt` (if non-null) inside quantize_bf16_to_fp8_kernel.
 */
void gemm_linear_fwd_fp8_with_amax(CudaContext& ctx, const bf16* X, const float* amax_x_slot,
                                   float* next_amax_zero_opt, const bf16* W, const bf16* bias_opt,
                                   bf16* Y, int M, int N, int K, int weight_cache_override = -1);

/**
 * @brief Row-major linear backward:
 *        dX[M, K] = dY[M, N] * W[N, K] (if dX != nullptr)
 *        dW[N, K] (+)= dY[M, N]^T * X[M, K] (if dW != nullptr)
 *        dbias[N] (+)= sum_m dY[m, n] (if dbias != nullptr)
 */
void gemm_linear_bwd(CudaContext& ctx, const bf16* dY, const bf16* X, const bf16* W, bf16* dX,
                     bf16* dW, bf16* dbias_opt, int M, int N, int K, PrecisionMode mode,
                     bool accumulate_dW = true, bool accumulate_dX = false);

/**
 * @brief Direct BF16 matrix multiply for Muon Newton-Schulz: C[M, N] = alpha * op(A) * op(B) + beta * C.
 */
void gemm_bf16_raw(CudaContext& ctx, bool transA, bool transB, int M, int N, int K, float alpha,
                   const bf16* A, int lda, const bf16* B, int ldb, float beta, bf16* C, int ldc);

/**
 * @brief Strided-batched BF16 GEMM with separate C and D outputs:
 *        D[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b] (row-major).
 */
void gemm_bf16_strided_batched(CudaContext& ctx, bool transA, bool transB, int M, int N, int K,
                               float alpha, const bf16* A, int lda, long long strideA,
                               const bf16* B, int ldb, long long strideB, float beta,
                               const bf16* C, int ldc, long long strideC, bf16* D, int ldd,
                               long long strideD, int batch_count);

/**
 * @brief Fast Blackwell sm_120f MXFP8 (VEC32_UE8M0) GEMM for Muon Newton-Schulz:
 *        Computes row-major D[M, N] = A[M, K] * B[N, K]^T + beta * C[M, N].
 *        When A == B (symmetric Gram matrix), quantizes A only once.
 *        Returns false if shapes are unaligned (requires M, N, K multiples of 128).
 */
bool gemm_mxfp8_tn_raw(CudaContext& ctx, const bf16* A, const bf16* B, const bf16* C_opt, bf16* D,
                       int M, int N, int K, float beta = 0.0f);

/**
 * @brief Fast Blackwell sm_120f MXFP8 GEMM for row-major D[M, N] = B_sym[M, M] * X[M, N] + beta * X[M, N],
 *        using tiled transpose+MXFP8 quantization of X and single quantization of symmetric B_sym.
 */
bool gemm_mxfp8_sym_left_raw(CudaContext& ctx, const bf16* B_sym, const bf16* X, bf16* D, int M,
                             int N, float beta);

/**
 * @brief Standalone Blackwell sm_120f inline-PTX MXFP8 Tensor Core microkernel
 *        (mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X).
 *        Computes D[M, N] = A_fp8[M, K] * B_fp8[N, K]^T using per-32 UE8M0 block scales.
 *        Requires M % 16 == 0, N % 8 == 0, K % 32 == 0.
 */
void mxfp8_sm120f_ptx_gemm_f32(CudaContext& ctx, const bf16* A_bf16, const bf16* B_bf16,
                               float* D_f32, int M, int N, int K);

// ============================================================================
// 2. Norms, AdaLN-Single, 3D-mRoPE, SwiGLU, Residuals, Masked Attention Pooling
// ============================================================================

void sinusoidal_timestep_256_fwd(CudaContext& ctx, const float* t, bf16* out, int B, int dim,
                                 float* zero_two_slots = nullptr);

void add_bf16(CudaContext& ctx, const bf16* a, const bf16* b, bf16* out, size_t n);
void add_inplace_bf16(CudaContext& ctx, bf16* dst, const bf16* src, size_t n);

void rmsnorm_fwd(CudaContext& ctx, const bf16* x, const bf16* weight, bf16* y, float* rstd,
                 int rows, int D, float eps = 1e-6f);
void rmsnorm_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, const bf16* weight,
                 const float* rstd, bf16* dx, bf16* dweight, int rows, int D);

/**
 * @brief Fused RMSNorm + AdaLN-Single modulation:
 *        y[b, t, d] = rmsnorm(x[b, t, d], w[d]) * (1 + global_g[b, d] + tbl_g[d]) +
 *                     (global_b[b, d] + tbl_b[d])
 */
void rmsnorm_adaln_fwd(CudaContext& ctx, const bf16* x, const bf16* w, const bf16* global_mod,
                       const bf16* table_mod, int mod_stride, int g_slot, int b_slot, bf16* y,
                       float* rstd, int B, int T, int D, float eps = 1e-6f,
                       float* out_amax_opt = nullptr);

/**
 * @brief Fused RMSNorm + AdaLN-Single directly outputting MXFP8 E4M3 + 128x4 swizzled UE8M0
 *        scales (eliminates BF16 intermediate write/read and standalone quantize_mxfp8 launch).
 */
void rmsnorm_adaln_mxfp8_fwd(CudaContext& ctx, const bf16* x, const bf16* w,
                             const bf16* global_mod, const bf16* table_mod, int mod_stride,
                             int g_slot, int b_slot, fp8_e4m3* q_out, uint8_t* sf_out, int B, int T,
                             int D, float eps = 1e-6f);

/**
 * @brief Fused U-Skip injection + RMSNorm + AdaLN-Single:
 *        x_out = prev + gate * skip (on visual slice if visual_only),
 *        y_out = rmsnorm_adaln(x_out, ...) with optional tensor amax tracking.
 */
void uskip_rmsnorm_adaln_fwd(CudaContext& ctx, const bf16* prev, const bf16* skip, const bf16* gate,
                             const bf16* w, const bf16* global_mod, const bf16* table_mod,
                             int mod_stride, int g_slot, int b_slot, bf16* x_out, bf16* y_out,
                             float* rstd, int B, int L, int N_img, int D, bool visual_only,
                             float eps = 1e-6f, float* out_amax_opt = nullptr);

/**
 * @brief Fused U-Skip injection + RMSNorm + AdaLN-Single directly outputting MXFP8 + swizzled scales.
 */
void uskip_rmsnorm_adaln_mxfp8_fwd(CudaContext& ctx, const bf16* prev, const bf16* skip,
                                   const bf16* gate, const bf16* w, const bf16* global_mod,
                                   const bf16* table_mod, int mod_stride, int g_slot, int b_slot,
                                   bf16* x_out, fp8_e4m3* q_out, uint8_t* sf_out, int B, int L,
                                   int N_img, int D, bool visual_only, float eps = 1e-6f);

void rmsnorm_adaln_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, const bf16* w,
                       const bf16* global_mod, const bf16* table_mod, const float* rstd,
                       int mod_stride, int g_slot, int b_slot, bf16* dx, bf16* dw,
                       bf16* dglobal_mod, bf16* dtable_mod, int B, int T, int D);

/**
 * @brief Gated residual: out[b, t, d] = x[b, t, d] + (global_mod[b, a_slot, d] + table_mod[a_slot, d]) * h[b, t, d].
 */
void gated_residual_fwd(CudaContext& ctx, const bf16* x, const bf16* h, const bf16* global_mod,
                        const bf16* table_mod, int mod_stride, int a_slot, bf16* out, int B, int T,
                        int D);

/**
 * @brief Fused gated residual + next-subblock RMSNorm + AdaLN-Single:
 *        out = x + alpha * h; norm_out = rmsnorm_adaln(out, norm_w, next_global, next_table, ...).
 *        Eliminates a full [B, T, D] global memory round-trip between subblocks.
 */
void gated_residual_rmsnorm_adaln_fwd(CudaContext& ctx, const bf16* x, const bf16* h,
                                      const bf16* res_global_mod, const bf16* res_table_mod,
                                      int res_mod_stride, int a_slot, const bf16* norm_w,
                                      const bf16* norm_global_mod, const bf16* norm_table_mod,
                                      int norm_mod_stride, int g_slot, int b_slot, bf16* res_out,
                                      bf16* norm_out, float* rstd, int B, int T, int D,
                                      float eps = 1e-6f, float* out_amax_opt = nullptr);

/**
 * @brief Fused gated residual (BF16) + RMSNorm + AdaLN-Single directly outputting MXFP8 + scales.
 */
void gated_residual_rmsnorm_adaln_mxfp8_fwd(
    CudaContext& ctx, const bf16* x, const bf16* h, const bf16* res_global_mod,
    const bf16* res_table_mod, int res_mod_stride, int a_slot, const bf16* norm_w,
    const bf16* norm_global_mod, const bf16* norm_table_mod, int norm_mod_stride, int g_slot,
    int b_slot, bf16* res_out, fp8_e4m3* q_out, uint8_t* sf_out, int B, int T, int D,
    float eps = 1e-6f);

/**
 * @brief Fused previous-block gated residual + U-Skip injection + RMSNorm + AdaLN-Single:
 *        z_prev = res_x + alpha_res * res_h (in registers),
 *        x_out = z_prev + gate * skip (on visual slice if visual_only),
 *        y_out = rmsnorm_adaln(x_out, ...) with optional tensor amax tracking.
 */
void gated_residual_uskip_rmsnorm_adaln_fwd(
    CudaContext& ctx, const bf16* res_x, const bf16* res_h, const bf16* res_global_mod,
    const bf16* res_table_mod, int res_mod_stride, int a_slot, const bf16* skip, const bf16* gate,
    const bf16* norm_w, const bf16* norm_global_mod, const bf16* norm_table_mod,
    int norm_mod_stride, int g_slot, int b_slot, bf16* x_out, bf16* y_out, float* rstd, int B,
    int L, int N_img, int D, bool visual_only, float eps = 1e-6f, float* out_amax_opt = nullptr);

/**
 * @brief Fused previous-block gated residual + U-Skip + RMSNorm + AdaLN-Single directly
 *        outputting MXFP8 E4M3 + 128x4 swizzled UE8M0 scales.
 */
void gated_residual_uskip_rmsnorm_adaln_mxfp8_fwd(
    CudaContext& ctx, const bf16* res_x, const bf16* res_h, const bf16* res_global_mod,
    const bf16* res_table_mod, int res_mod_stride, int a_slot, const bf16* skip, const bf16* gate,
    const bf16* norm_w, const bf16* norm_global_mod, const bf16* norm_table_mod,
    int norm_mod_stride, int g_slot, int b_slot, bf16* x_out, fp8_e4m3* q_out, uint8_t* sf_out,
    int B, int L, int N_img, int D, bool visual_only, float eps = 1e-6f);

void gated_residual_bwd(CudaContext& ctx, const bf16* dout, const bf16* h, const bf16* global_mod,
                        const bf16* table_mod, int mod_stride, int a_slot, bf16* dx, bf16* dh,
                        bf16* dglobal_mod, bf16* dtable_mod, int B, int T, int D);

/**
 * @brief Additive U-Skip injection on visual slice (or full sequence if !visual_only):
 *        out[b, n, d] = prev[b, n, d] + gate[d] * skip[b, n, d] for n >= L (or all n).
 */
void uskip_add_fwd(CudaContext& ctx, const bf16* prev, const bf16* skip, const bf16* gate,
                   bf16* out, int B, int L, int N_img, int D, bool visual_only);

void uskip_add_bwd(CudaContext& ctx, const bf16* dout, const bf16* skip, const bf16* gate,
                   bf16* dprev, bf16* dskip, bf16* dgate, int B, int L, int N_img, int D,
                   bool visual_only);

/**
 * @brief Precompute per-batch L_valid[B] and 3D-mRoPE cos/sin table [B, N_tot, 64]
 *        (interleaved [cos0, sin0, cos1, sin1, ..., cos31, sin31]) once per forward pass
 *        so all attention heads and transformer blocks avoid recomputing powf/sincosf/mask scans.
 */
void prepare_3d_mrope_cache(CudaContext& ctx, const uint8_t* text_mask, int B, int L, int H_32,
                            int W_32, RopeScalingMode rope_mode, int base_grid, float theta,
                            bool is_1d_text_only, float* cos_sin_out, int* l_valid_out);

/**
 * @brief Fused QK-RMSNorm (d_head=64) + 3D-mRoPE (16, 24, 24) on packed QKV [B, N_tot, 3*H*64].
 *        Splits into Q, K, V [B, N_tot, H, 64] with Q and K normalized & rotated.
 */
void qk_rmsnorm_3d_mrope_fwd(CudaContext& ctx, const bf16* qkv, const bf16* q_norm_w,
                             const bf16* k_norm_w, const uint8_t* text_mask, bf16* Q_out,
                             bf16* K_out, bf16* V_out, float* q_rstd, float* k_rstd, int B, int L,
                             int H_32, int W_32, int H, RopeScalingMode rope_mode, int base_grid,
                             float theta, bool is_1d_text_only = false,
                             const float* cos_sin_cache = nullptr);

/**
 * @brief Fused QK-RMSNorm + 3D-mRoPE directly outputting head-contiguous per-64-tile quantized
 *        FP8 E4M3 Q, K, and k_perm-transposed V_T plus per-tile scales for sm_120f FP8 FlashAttn.
 *        Padded text tokens (mask == 0) are zeroed and excluded from tile amax (exact isolation).
 */
void qk_rmsnorm_3d_mrope_fp8_fwd(CudaContext& ctx, const bf16* qkv, const bf16* q_norm_w,
                                 const bf16* k_norm_w, const uint8_t* text_mask, fp8_e4m3* Q_fp8,
                                 fp8_e4m3* K_fp8, fp8_e4m3* V_fp8_T, float* q_scales,
                                 float* k_scales, float* v_scales, int B, int L, int H_32, int W_32,
                                 int H, RopeScalingMode rope_mode, int base_grid, float theta,
                                 bool is_1d_text_only = false,
                                 const float* cos_sin_cache = nullptr);

void qk_rmsnorm_3d_mrope_bwd(CudaContext& ctx, const bf16* dQ, const bf16* dK, const bf16* dV,
                             const bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                             const float* q_rstd, const float* k_rstd, const uint8_t* text_mask,
                             bf16* dqkv, bf16* dq_norm_w, bf16* dk_norm_w, int B, int L, int H_32,
                             int W_32, int H, RopeScalingMode rope_mode, int base_grid, float theta,
                             bool is_1d_text_only = false,
                             const float* cos_sin_cache = nullptr);

void swiglu_fwd(CudaContext& ctx, const bf16* gate_up, bf16* out, int rows, int d_ffn,
                float* out_amax_opt = nullptr);
void swiglu_mxfp8_fwd(CudaContext& ctx, const bf16* gate_up, fp8_e4m3* q_out, uint8_t* sf_out,
                      int rows, int d_ffn);
void swiglu_bwd(CudaContext& ctx, const bf16* dout, const bf16* gate_up, bf16* dgate_up, int rows,
                int d_ffn);

void silu_fwd(CudaContext& ctx, const bf16* x, bf16* y, size_t n);
void silu_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, bf16* dx, size_t n);

void gelu_fwd(CudaContext& ctx, const bf16* x, bf16* y, size_t n, float* out_amax_opt = nullptr);
void gelu_mxfp8_fwd(CudaContext& ctx, const bf16* x, fp8_e4m3* q_out, uint8_t* sf_out, int rows,
                    int K);
void gelu_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, bf16* dx, size_t n);

/**
 * @brief Multi-head masked attention pooling:
 *        Given x_norm [B, L, H*d_head], logits [B, L, H], mask [B, L]:
 *        computes masked softmax over L -> weighted sum [B, H*d_head].
 *        Empty-prompt safe (L_valid == 0 -> exact 0.0, zero NaNs).
 */
void masked_attn_pool_fwd(CudaContext& ctx, const bf16* x_norm, const bf16* logits,
                          const uint8_t* mask, bf16* pooled, float* weights_out, int B, int L,
                          int H, int d_head);

void masked_attn_pool_bwd(CudaContext& ctx, const bf16* dpooled, const bf16* x_norm,
                          const float* weights, const uint8_t* mask, bf16* dx_norm, bf16* dlogits,
                          int B, int L, int H, int d_head);

// ============================================================================
// 3. Blackwell sm_120f FlashAttention (d_head = 64, fwd + bwd, pad-mask safe)
// ============================================================================

void flash_attn_sm120f_fwd(CudaContext& ctx, const bf16* Q, const bf16* K, const bf16* V,
                           const uint8_t* text_mask, bf16* O, float* lse, int B, int N_tot, int L,
                           int H, int d_head, float softmax_scale);

/**
 * @brief Blackwell sm_120f FP8 E4M3 FlashAttention forward (mma.sync.aligned.m16n8k32.e4m3).
 *        Supports direct BF16 output, BF16 + tensor amax (FP8_DYNAMIC), or direct MXFP8 output
 *        (q_out + sf_out) to fuse out post-attention quantization.
 */
void flash_attn_sm120f_fp8_fwd(CudaContext& ctx, const fp8_e4m3* Q_fp8, const fp8_e4m3* K_fp8,
                               const fp8_e4m3* V_fp8_T, const float* q_scales,
                               const float* k_scales, const float* v_scales,
                               const uint8_t* text_mask, bf16* O_bf16_opt, float* out_amax_opt,
                               fp8_e4m3* O_mxfp8_opt, uint8_t* sf_mxfp8_opt, int B, int N_tot,
                               int L, int H, int d_head, float softmax_scale);

void flash_attn_sm120f_bwd(CudaContext& ctx, const bf16* Q, const bf16* K, const bf16* V,
                           const bf16* O, const bf16* dO, const float* lse,
                           const uint8_t* text_mask, bf16* dQ, bf16* dK, bf16* dV, int B,
                           int N_tot, int L, int H, int d_head, float softmax_scale);

// ============================================================================
// 4. Spatial, FLUX.2 Latent Norm & ConvNeXt Kernels
// ============================================================================

/**
 * @brief Apply or invert FLUX.2 128-channel vae.bn subpixel shift/scale on NCHW [B, 32, H_8, W_8].
 *        Forward: x_norm = (x - mean) / std; Inverse: x = x_norm * std + mean.
 */
void flux2_latent_norm(CudaContext& ctx, const bf16* in, bf16* out, const float* mean_128,
                       const float* std_128, int B, int C, int H_8, int W_8, bool inverse);

void pixel_unshuffle2_nchw_to_nhwc_fwd(CudaContext& ctx, const bf16* in_nchw, bf16* out_nhwc, int B,
                                       int C, int H_8, int W_8);
void pixel_unshuffle2_nchw_to_nhwc_bwd(CudaContext& ctx, const bf16* dout_nhwc, bf16* din_nchw,
                                       int B, int C, int H_8, int W_8);

void pixel_shuffle2_nhwc_to_nchw_fwd(CudaContext& ctx, const bf16* in_nhwc, bf16* out_nchw, int B,
                                     int C_out, int H_16, int W_16);
void pixel_shuffle2_nhwc_to_nchw_bwd(CudaContext& ctx, const bf16* dout_nchw, bf16* din_nhwc, int B,
                                     int C_out, int H_16, int W_16);

void pixel_shuffle2_nhwc_fwd(CudaContext& ctx, const bf16* in_nhwc, bf16* out_nhwc, int B,
                             int C_out, int H_in, int W_in);
void pixel_shuffle2_nhwc_bwd(CudaContext& ctx, const bf16* dout_nhwc, bf16* din_nhwc, int B,
                             int C_out, int H_in, int W_in);

void depthwise_conv7x7_nhwc_fwd(CudaContext& ctx, const bf16* x, const bf16* w, bf16* y, int B,
                                int H, int W, int C);
void depthwise_conv7x7_nhwc_bwd(CudaContext& ctx, const bf16* dy, const bf16* x, const bf16* w,
                                bf16* dx, bf16* dw, int B, int H, int W, int C);

void im2col_3x3_nhwc(CudaContext& ctx, const bf16* x, bf16* cols, int B, int H, int W, int C);
void col2im_3x3_nhwc(CudaContext& ctx, const bf16* dcols, bf16* dx, int B, int H, int W, int C);

void patch2x2_fold_nhwc(CudaContext& ctx, const bf16* x, bf16* patches, int B, int H_16, int W_16,
                        int C);
void patch2x2_unfold_nhwc(CudaContext& ctx, const bf16* dpatches, bf16* dx, int B, int H_16,
                          int W_16, int C);

void concat_channels_nhwc_fwd(CudaContext& ctx, const bf16* a, const bf16* b, bf16* out, int rows,
                              int C_a, int C_b);
void concat_channels_nhwc_bwd(CudaContext& ctx, const bf16* dout, bf16* da, bf16* db, int rows,
                              int C_a, int C_b);

void concat_seq_fwd(CudaContext& ctx, const bf16* txt, const bf16* img, bf16* z, int B, int L,
                    int N_img, int D);
void concat_seq_bwd(CudaContext& ctx, const bf16* dz, bf16* dtxt, bf16* dimg, int B, int L,
                    int N_img, int D);

void slice_visual_fwd(CudaContext& ctx, const bf16* z, bf16* img, int B, int L, int N_img, int D);
void slice_visual_bwd_add(CudaContext& ctx, const bf16* dimg, bf16* dz, int B, int L, int N_img,
                          int D);

// ============================================================================
// 5. Losses, Timestep Sampling, Muon (NS-5), AdamW & EMA
// ============================================================================

void sample_shifted_logit_normal_t(CudaContext& ctx, float* t_out, int B, float alpha);

void rect_flow_interpolate(CudaContext& ctx, const bf16* x0, const bf16* eps, const float* t,
                           bf16* x_t, bf16* v_target, int B, size_t elems_per_sample);

float mse_loss_fwd_bwd(CudaContext& ctx, const bf16* pred, const bf16* target, bf16* dpred,
                       size_t n, float weight, bool accumulate_grad);
void mse_loss_fwd_bwd_async(CudaContext& ctx, const bf16* pred, const bf16* target, bf16* dpred,
                            size_t n, float weight, bool accumulate_grad, float* d_loss_out);

float cosine_repa_loss_fwd_bwd(CudaContext& ctx, const bf16* pred, const bf16* target, bf16* dpred,
                               int num_tokens, int D, float weight);
void cosine_repa_loss_fwd_bwd_async(CudaContext& ctx, const bf16* pred, const bf16* target,
                                    bf16* dpred, int num_tokens, int D, float weight,
                                    float* d_loss_out);

float feature_distill_loss_fwd_bwd(CudaContext& ctx, const bf16* pred, const bf16* target,
                                   bf16* dpred, int num_tokens, int D, float weight);
void feature_distill_loss_fwd_bwd_async(CudaContext& ctx, const bf16* pred, const bf16* target,
                                        bf16* dpred, int num_tokens, int D, float weight,
                                        float* d_loss_out);

float dmd2_velocity_surrogate_bwd(CudaContext& ctx, const bf16* v_real_cfg, const bf16* v_fake,
                                  const float* t_dmd, bf16* dx0_hat, int B, size_t elems_per_sample,
                                  float weight);
void dmd2_velocity_surrogate_bwd_async(CudaContext& ctx, const bf16* v_real_cfg, const bf16* v_fake,
                                       const float* t_dmd, bf16* dx0_hat, int B,
                                       size_t elems_per_sample, float weight, float* d_loss_out);

void euler_rf_step(CudaContext& ctx, bf16* x_t, const bf16* v_pred, float dt, size_t n);
void cfg_combine_velocity(CudaContext& ctx, const bf16* v_uncond, const bf16* v_cond, bf16* v_out,
                          float cfg_scale, size_t n);

void adamw_step_cuda(CudaContext& ctx, bf16* param_bf16, float* master_f32, const bf16* grad_bf16,
                     float* m_f32, float* v_f32, size_t n, float lr, float beta1, float beta2,
                     float wd, float eps, int step, float grad_scale);

struct TensorSpan {
    bf16* dst;
    const bf16* src;
    size_t n;
};

struct AdamWParamDesc {
    bf16* param_bf16;
    float* master_f32;
    const bf16* grad_bf16;
    float* m_f32;
    float* v_f32;
    size_t n;
    float wd;
};

struct MuonSliceDesc {
    bf16* param_bf16;
    float* master_f32;
    const bf16* grad_bf16;
    bf16* momentum_bf16;
    float wd;
};

void compute_grad_clip_scale_cuda(CudaContext& ctx, const float* d_norm_sq, float max_norm,
                                  float inv_accum_scale, float* d_grad_scale_out);

void zero_tensors_multi_cuda(CudaContext& ctx, const TensorSpan* d_spans, int num_spans);

void adamw_step_multi_cuda(CudaContext& ctx, const AdamWParamDesc* d_descs, int num_descs,
                           float lr, float beta1, float beta2, float eps, int step,
                           const float* d_grad_scale);

void muon_ns5_step_cuda(CudaContext& ctx, bf16* param_bf16, float* master_f32,
                        const bf16* grad_bf16, bf16* momentum_bf16, int num_slices, int rows,
                        int cols, float lr, float momentum, float wd, int ns_steps,
                        float grad_scale);

void muon_ns5_batched_group_cuda(CudaContext& ctx, const MuonSliceDesc* host_slices, int num_slices,
                                 int rows, int cols, float lr, float momentum, int ns_steps,
                                 float grad_scale);

void muon_ns5_batched_group_dev_cuda(CudaContext& ctx, const MuonSliceDesc* d_slices,
                                     int num_slices, int rows, int cols, float lr, float momentum,
                                     int ns_steps, const float* d_grad_scale);

void ema_update_cuda(CudaContext& ctx, bf16* ema_bf16, const bf16* param_bf16, size_t n,
                     float decay);

void ema_update_multi_cuda(CudaContext& ctx, const TensorSpan* host_spans, int num_spans,
                           float decay);
void ema_update_multi_dev_cuda(CudaContext& ctx, const TensorSpan* d_spans, int num_spans,
                               float decay);

float compute_grad_norm_sq_cuda(CudaContext& ctx, const bf16* grad, size_t n);
void accumulate_grad_norm_sq_cuda(CudaContext& ctx, const bf16* grad, size_t n,
                                  float* d_norm_sq_accum);
void accumulate_grad_norm_sq_multi_cuda(CudaContext& ctx, const TensorSpan* host_spans,
                                        int num_spans, float* d_norm_sq_accum);
void accumulate_grad_norm_sq_multi_dev_cuda(CudaContext& ctx, const TensorSpan* d_spans,
                                            int num_spans, float* d_norm_sq_accum);

}  // namespace udit
