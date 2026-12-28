#pragma once

/**
 * @file udit_model.h
 * @brief Complete U-DiT-0.4B (Single-Stream) model definition, activation cache with
 *        optional DiT gradient checkpointing, auxiliary training heads, and checkpoint I/O.
 */

#include "udit_common.cuh"
#include "udit_config.h"
#include "udit_kernels.cuh"
#include "udit_tensor.h"

#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace udit {

/** @brief ConvNeXt block parameter handles (C=512, dw 7x7, exp=4 -> 2048, AdaLN-Single). */
struct ConvNeXtBlockParams {
    ParamTensor* dw_w = nullptr;        ///< [C, 49]
    ParamTensor* norm_w = nullptr;      ///< [C]
    ParamTensor* adaln_tbl = nullptr;   ///< [3, C] (row 2 alpha_c zero-init)
    ParamTensor* pw1_w = nullptr;       ///< [C*4, C] (Muon)
    ParamTensor* pw1_b = nullptr;       ///< [C*4]
    ParamTensor* pw2_w = nullptr;       ///< [C, C*4] (Muon)
    ParamTensor* pw2_b = nullptr;       ///< [C]
};

/** @brief Transformer block parameter handles (used by Core DiT and Text Refiner). */
struct TransformerBlockParams {
    ParamTensor* norm1_w = nullptr;     ///< [D]
    ParamTensor* norm2_w = nullptr;     ///< [D]
    ParamTensor* adaln_tbl = nullptr;   ///< [6, D] (rows 2 & 5 alpha zero-init)
    ParamTensor* w_qkv = nullptr;       ///< [3*D, D] (Muon: 3 slices of [D, D])
    ParamTensor* w_o = nullptr;         ///< [D, D] (Muon)
    ParamTensor* q_norm_w = nullptr;    ///< [H, 64] = [D]
    ParamTensor* k_norm_w = nullptr;    ///< [H, 64] = [D]
    ParamTensor* w_gate_up = nullptr;   ///< [2*D_ffn, D] (Muon: 2 slices of [D_ffn, D])
    ParamTensor* w_down = nullptr;      ///< [D, D_ffn] (Muon)
};

/** @brief Auxiliary training-only heads (excluded from 390.2M inference backbone). */
struct AuxHeadParams {
    // REPA Projector: Conv1x1(D, 4*D_dino) -> PixelShuffle(2) -> SiLU -> Conv1x1(D_dino, D_dino)
    ParamTensor* repa_up_w = nullptr;
    ParamTensor* repa_up_b = nullptr;
    ParamTensor* repa_out_w = nullptr;
    ParamTensor* repa_out_b = nullptr;

    // Teacher 64x64 Feature Projectors (Decoder ConvNeXt blocks 3 and 7)
    ParamTensor* feat_proj0_w = nullptr;  ///< [D_teacher, C_conv]
    ParamTensor* feat_proj0_b = nullptr;  ///< [D_teacher]
    ParamTensor* feat_proj1_w = nullptr;  ///< [D_teacher, C_conv]
    ParamTensor* feat_proj1_b = nullptr;  ///< [D_teacher]

    // DMD2 lightweight bottleneck discriminator head: Linear(D, 1)
    ParamTensor* dmd2_disc_w = nullptr;
    ParamTensor* dmd2_disc_b = nullptr;
};

/** @brief Cached intermediate tensors for ConvNeXt block backward. */
struct ConvNeXtBlockAct {
    DeviceBuffer<bf16> x_in;
    DeviceBuffer<bf16> dw_out;
    DeviceBuffer<float> rstd;
    DeviceBuffer<bf16> mod_out;
    DeviceBuffer<bf16> pw1_out;
    DeviceBuffer<bf16> act_out;
    DeviceBuffer<bf16> pw2_out;
};

/** @brief Cached intermediate tensors for Transformer block backward (or recomputed if checkpointed). */
struct TransformerBlockAct {
    DeviceBuffer<bf16> x_in;
    DeviceBuffer<float> rstd1;
    DeviceBuffer<bf16> norm1_out;
    DeviceBuffer<bf16> qkv;
    DeviceBuffer<bf16> Q;
    DeviceBuffer<bf16> K;
    DeviceBuffer<bf16> V;
    DeviceBuffer<fp8_e4m3> Q_fp8;
    DeviceBuffer<fp8_e4m3> K_fp8;
    DeviceBuffer<fp8_e4m3> V_fp8_T;
    DeviceBuffer<float> qkv_fp8_scales;
    DeviceBuffer<float> q_rstd;
    DeviceBuffer<float> k_rstd;
    DeviceBuffer<bf16> attn_out;
    DeviceBuffer<float> lse;
    DeviceBuffer<bf16> proj_out;
    DeviceBuffer<bf16> x_mid;
    DeviceBuffer<float> rstd2;
    DeviceBuffer<bf16> norm2_out;
    DeviceBuffer<bf16> gate_up;
    DeviceBuffer<bf16> swiglu_out;
    DeviceBuffer<bf16> ffn_out;
};

/** @brief Forward outputs & auxiliary feature taps. */
struct ForwardOutputs {
    DeviceBuffer<bf16> v_pred;       ///< [B, 32, H_8, W_8] NCHW
    DeviceBuffer<bf16> c_pool;       ///< [B, D] pooled text embedding (for inspection/tests)
    DeviceBuffer<bf16> repa_proj;    ///< [B, H_16, W_16, D_dino] (populated when run_repa=true)
    DeviceBuffer<bf16> feat_proj0;   ///< [B, H_16, W_16, D_teacher] (populated when run_distill=true)
    DeviceBuffer<bf16> feat_proj1;   ///< [B, H_16, W_16, D_teacher] (populated when run_distill=true)
    DeviceBuffer<bf16> disc_logit;   ///< [B, 1] (populated when run_disc=true)
};

/**
 * @brief Full U-DiT-0.4B (Single-Stream) model with CUDA 13.4 forward/backward,
 *        exact parameter budget accounting, zero-init enforcement, and checkpoint I/O.
 */
class UDiTModel {
public:
    UDiTModel(CudaContext& ctx, const UDiTConfig& cfg, bool allocate_training_state = true,
              bool allocate_aux_heads = true);
    ~UDiTModel();

    const UDiTConfig& config() const { return cfg_; }
    CudaContext& context() { return ctx_; }
    bool has_aux_heads() const { return has_aux_heads_; }

    /** @brief Compute exact parameter counts across all 6 RFC table rows & GMAC estimates. */
    BudgetReport audit_parameter_budget() const;

    /** @brief Verify all zero-initialized weights (out_conv, AdaLN alpha, U-skip gates) are 0. */
    bool verify_zero_init_invariants(std::string* failure_msg = nullptr) const;

    /** @brief Zero all parameter gradients asynchronously. */
    void zero_grad();

    /**
     * @brief Forward pass for arbitrary (H, W) divisible by 32px and dynamic text length L <= 256.
     *
     * @param x_t         Noisy latent [B, 32, H/8, W/8] NCHW BF16 (already FLUX.2 normalized)
     * @param t_dev       Timesteps [B] FP32 in [0, 1]
     * @param txt_hidden  Frozen Qwen3.5-0.8B hidden_states[-2] [B, L, d_txt] BF16
     * @param text_mask   Valid-token mask [B, L] uint8 (1=valid, 0=pad)
     * @param B, L, H, W  Batch size, text length, image height/width (multiples of 32)
     * @param out         Outputs (v_pred + optional REPA / Distill / Discriminator taps)
     * @param save_for_backward Store activations (or DiT checkpoints) for backward()
     * @param run_repa    Run REPA projector on DiT block 9 visual tokens
     * @param run_distill Run Teacher 64x64 projectors on Decoder ConvNeXt blocks 3 & 7
     * @param run_disc    Run DMD2 bottleneck discriminator head
     */
    void forward(const bf16* x_t, const float* t_dev, const bf16* txt_hidden,
                 const uint8_t* text_mask, int B, int L, int H, int W, ForwardOutputs& out,
                 bool save_for_backward = true, bool run_repa = false, bool run_distill = false,
                 bool run_disc = false, bool stop_after_dit = false,
                 bool reuse_text_cache = false);

    /**
     * @brief Precompute timestep-invariant text projection, attention pooler, pool MLP,
     *        and 1D/3D-mRoPE cos/sin tables once per prompt before a multi-NFE sampling loop.
     */
    void prepare_text_cache(const bf16* txt_hidden, const uint8_t* text_mask, int B, int L, int H,
                            int W, ForwardOutputs& out);

    /** @brief Invalidate cached timestep-invariant text projection & pooling outputs. */
    void invalidate_text_cache() {
        txt_cache_valid_ = false;
        rope_dit_cache_valid_ = false;
    }

    /** @brief Monotonic epoch bumped on weight updates, evictions, or activation reallocations. */
    uint64_t graph_epoch() const { return model_graph_epoch_; }

    /**
     * @brief Full reverse-mode autodiff accumulating gradients into all trainable parameters.
     *        Optional auxiliary upstream gradients (drepa, dfeat0, dfeat1, ddisc) may be nullptr.
     *        Optionally writes gradient w.r.t. input latent x_t into dx_t_out (used by DMD2).
     */
    void backward(const bf16* dv_pred, const bf16* drepa = nullptr, const bf16* dfeat0 = nullptr,
                  const bf16* dfeat1 = nullptr, const bf16* ddisc = nullptr,
                  bf16* dx_t_out = nullptr, bool skip_after_dit = false);

    /** @brief Apply hybrid Muon (NS-5) + AdamW step + EMA update. Returns global grad L2 norm. */
    float optimizer_step(int step_idx, float inv_accum_scale = 1.0f, bool sync_metrics = true);

    /** @brief Wait for any in-flight background CPU EMA update thread to complete. */
    void wait_cpu_ema();

    /** @brief Evict all parameter pointers owned by this model from CudaContext weight caches. */
    void evict_weight_cache() const;

    /** @brief Save backbone (or EMA shadow) weights to native binary .udit format. */
    void save_checkpoint(const std::string& path, bool use_ema = false,
                         bool include_aux = false) const;

    /** @brief Load weights from native binary .udit checkpoint into GPU BF16 & FP32 master. */
    void load_checkpoint(const std::string& path);

    /** @brief Access all registered parameter tensors (for tests & Python safetensors export). */
    const std::vector<std::unique_ptr<ParamTensor>>& params() const { return params_; }
    std::vector<std::unique_ptr<ParamTensor>>& params() { return params_; }

    /** @brief Effective number of Core DiT passes executed in the last forward() call. */
    int last_effective_dit_passes() const { return last_dit_passes_; }

    /** @brief Last global conditioning modulation vector (for testing). */
    const DeviceBuffer<bf16>& last_adaln_dit_mod() const { return act_adaln_dit_; }

private:
    ParamTensor* add_param(const std::string& name, ModuleGroup group, OptimGroup optim,
                           std::vector<int64_t> shape, bool apply_wd, bool zero_init,
                           int muon_slices = 1, int muon_rows = 0, int muon_cols = 0);

    void init_parameters();

    struct DeferredResidual {
        const bf16* x_mid = nullptr;
        const bf16* ffn_out = nullptr;
        const bf16* global_mod = nullptr;
        const bf16* table_mod = nullptr;
        bf16* res_out = nullptr;
    };

    void transformer_block_fwd(const TransformerBlockParams& p, const bf16* x_in,
                               const bf16* adaln_mod, const uint8_t* text_mask, bf16* x_out,
                               TransformerBlockAct& act, int B, int L, int H_32, int W_32,
                               bool is_1d_text_only, bool save_act,
                               const float* cos_sin_cache = nullptr,
                               bool skip_final_residual = false,
                               const bf16* uskip_skip = nullptr,
                               const bf16* uskip_gate = nullptr,
                               bf16* uskip_x_out = nullptr,
                               const DeferredResidual* prev_res = nullptr);

    void transformer_block_bwd(const TransformerBlockParams& p, const bf16* dx_out,
                               const bf16* adaln_mod, const uint8_t* text_mask,
                               const TransformerBlockAct& act, bf16* dx_in, bf16* dadaln_mod,
                               int B, int L, int H_32, int W_32, bool is_1d_text_only,
                               const float* cos_sin_cache = nullptr);

    void convnext_block_fwd(const ConvNeXtBlockParams& p, const bf16* x_in, const bf16* adaln_conv,
                            bf16* x_out, ConvNeXtBlockAct& act, int B, int H_16, int W_16,
                            bool save_act);

    void convnext_block_bwd(const ConvNeXtBlockParams& p, const bf16* dx_out,
                            const bf16* adaln_conv, const ConvNeXtBlockAct& act, bf16* dx_in,
                            bf16* dadaln_conv, int B, int H_16, int W_16);

    void build_static_optim_tables();
    void launch_async_cpu_ema(float effective_decay);

    CudaContext& ctx_;
    UDiTConfig cfg_;
    bool has_train_state_ = true;
    bool has_aux_heads_ = true;
    bool use_weight_cache_ = false;

    std::vector<std::unique_ptr<ParamTensor>> params_;

    // Conditioning (AdaLN-Single)
    ParamTensor* time_fc1_w_ = nullptr;
    ParamTensor* time_fc1_b_ = nullptr;
    ParamTensor* time_fc2_w_ = nullptr;
    ParamTensor* time_fc2_b_ = nullptr;
    ParamTensor* pool_fc_w_ = nullptr;
    ParamTensor* pool_fc_b_ = nullptr;
    ParamTensor* adaln_dit_w_ = nullptr;
    ParamTensor* adaln_conv_w_ = nullptr;
    ParamTensor* iter_emb_ = nullptr;  // Allocated only when looped_dit_v11 == true

    // Text Branch
    ParamTensor* txt_proj_norm_ = nullptr;
    ParamTensor* txt_proj_w_ = nullptr;
    ParamTensor* txt_proj_b_ = nullptr;
    ParamTensor* txt_pool_norm_ = nullptr;
    ParamTensor* txt_pool_score_w_ = nullptr;
    ParamTensor* txt_pool_out_w_ = nullptr;
    ParamTensor* txt_pool_out_b_ = nullptr;
    std::vector<TransformerBlockParams> text_refiner_;

    // Input Stem + Output Head
    ParamTensor* stem_conv_w_ = nullptr;
    ParamTensor* stem_conv_b_ = nullptr;
    ParamTensor* out_norm_w_ = nullptr;
    ParamTensor* out_adaln_tbl_ = nullptr;
    ParamTensor* out_conv_w_ = nullptr;
    ParamTensor* out_conv_b_ = nullptr;

    // Down / Up + Skip Fusion
    ParamTensor* down_conv_w_ = nullptr;
    ParamTensor* down_conv_b_ = nullptr;
    ParamTensor* up_conv_w_ = nullptr;
    ParamTensor* up_conv_b_ = nullptr;
    ParamTensor* skip_norm_w_ = nullptr;
    ParamTensor* skip_conv_w_ = nullptr;
    ParamTensor* skip_conv_b_ = nullptr;

    // ConvNeXt Encoder / Decoder
    std::vector<ConvNeXtBlockParams> enc_conv_;
    std::vector<ConvNeXtBlockParams> dec_conv_;

    // Core Single-Stream DiT + U-Skip gates
    std::vector<TransformerBlockParams> dit_blocks_;
    std::vector<ParamTensor*> uskip_gates_;

    // Auxiliary training heads
    AuxHeadParams aux_;

    // FLUX.2 128-channel latent normalization statistics (identity default)
    DeviceBuffer<float> vae_bn_mean_;
    DeviceBuffer<float> vae_bn_std_;

    // Forward/Backward activation cache (resized dynamically per (B, L, H, W))
    int cached_B_ = 0, cached_L_ = 0, cached_H_ = 0, cached_W_ = 0;
    int last_dit_passes_ = 0;
    bool cached_run_repa_ = false, cached_run_distill_ = false, cached_run_disc_ = false;
    const bf16* cached_x_t_ = nullptr;
    const bf16* cached_txt_in_ = nullptr;
    const uint8_t* cached_mask_ = nullptr;

    // Cached activations along pipeline
    DeviceBuffer<bf16> act_txt_norm_, act_txt_proj_;
    DeviceBuffer<float> act_txt_rstd_;
    DeviceBuffer<bf16> act_pool_norm_, act_pool_logits_, act_pool_weighted_, act_c_pool_;
    DeviceBuffer<float> act_pool_rstd_, act_pool_weights_;
    DeviceBuffer<bf16> act_t_sin_, act_t_fc1_, act_t_silu_, act_t_emb_;
    DeviceBuffer<bf16> act_pool_silu_, act_pool_emb_, act_e_, act_e_silu_;
    DeviceBuffer<bf16> act_adaln_dit_, act_adaln_conv_;
    DeviceBuffer<bf16> act_adaln_dit_loop_[2];
    DeviceBuffer<bf16> act_e_loop_[2], act_e_loop_silu_[2];

    std::vector<TransformerBlockAct> act_refiner_;
    DeviceBuffer<bf16> act_txt_refined_;

    DeviceBuffer<bf16> act_unshuf_, act_stem_col_, act_stem_out_;
    std::vector<ConvNeXtBlockAct> act_enc_conv_;
    std::vector<DeviceBuffer<bf16>> act_enc_conv_inputs_;  // Used when grad_checkpoint_convnext
    ConvNeXtBlockAct act_conv_scratch_;                    // Reused for inference & ConvNeXt ckpt
    DeviceBuffer<bf16> act_h_enc64_;
    DeviceBuffer<bf16> act_down_patches_, act_h_img_in_;
    DeviceBuffer<bf16> act_z0_;

    // DiT execution schedule record (length 26 normally, 34 in Looped-DiT v1.1)
    struct DitStepRecord {
        int block_idx = 0;
        int loop_iter = -1;     // -1 outside loop, 0 or 1 inside loop
        int uskip_src_idx = -1; // >= 0 if U-skip added at input
    };
    std::vector<DitStepRecord> dit_schedule_;
    std::vector<DeviceBuffer<bf16>> act_dit_inputs_;      // Saved Z_in (after U-skip) per step (ckpt only)
    std::vector<DeviceBuffer<bf16>> act_uskip_saved_;     // Saved visual-only (or full) Z_out^(i)
    std::vector<TransformerBlockAct> act_dit_full_;       // Full acts when !grad_checkpoint_dit && save
    TransformerBlockAct act_dit_scratch_;                 // Single-block inference & recompute scratch

    // Reusable stream-bound ping-pong & backward workspace buffers (zero per-step allocs)
    DeviceBuffer<bf16> ws_txt_a_, ws_txt_b_;
    DeviceBuffer<bf16> ws_conv_a_, ws_conv_b_;
    DeviceBuffer<bf16> ws_dit_a_, ws_dit_b_, ws_dit_in_;
    DeviceBuffer<bf16> ws_tb_dffn_, ws_tb_dswiglu_, ws_tb_dgate_up_, ws_tb_dnorm2_, ws_tb_dx_mid_;
    DeviceBuffer<bf16> ws_tb_dproj_, ws_tb_dattn_, ws_tb_dQ_, ws_tb_dK_, ws_tb_dV_, ws_tb_dqkv_;
    DeviceBuffer<bf16> ws_tb_dnorm1_;
    DeviceBuffer<bf16> ws_cb_dpw2_, ws_cb_dact_, ws_cb_dpw1_, ws_cb_dmod_, ws_cb_ddw_;
    DeviceBuffer<bf16> ws_bwd_a_, ws_bwd_b_, ws_bwd_c_, ws_bwd_col_;
    DeviceBuffer<bf16> ws_dadaln_dit_, ws_dadaln_conv_, ws_dadaln_loop_[2];
    std::vector<DeviceBuffer<bf16>> ws_duskip_accum_;

    // Precomputed 3D-mRoPE cos/sin caches for refiner (1D text) and Core DiT (3D text+img)
    DeviceBuffer<float> rope_cos_sin_txt_;
    DeviceBuffer<float> rope_cos_sin_dit_;
    DeviceBuffer<int> rope_l_valid_;

    // Pre-uploaded GPU optimizer tables (built once at init; zero per-step H2D uploads)
    DeviceBuffer<TensorSpan> d_grad_spans_;
    DeviceBuffer<TensorSpan> d_ema_spans_;
    DeviceBuffer<AdamWParamDesc> d_adamw_descs_;
    struct MuonBucketDevice {
        int rows = 0;
        int cols = 0;
        int num_slices = 0;
        DeviceBuffer<MuonSliceDesc> d_slices;
    };
    std::vector<MuonBucketDevice> d_muon_buckets_;

    // Async pinned CPU EMA staging (single pinned buffer + background worker thread)
    PinnedHostBuffer<bf16> ema_cpu_staging_;
    cudaEvent_t ema_copy_event_ = nullptr;
    std::thread ema_cpu_thread_;
    std::string ema_cpu_error_;
    int ema_steps_since_update_ = 0;

    // Text conditioning & 3D-mRoPE caches for multi-NFE inference
    bool txt_cache_valid_ = false;
    const bf16* txt_cache_ptr_ = nullptr;
    const uint8_t* txt_cache_mask_ptr_ = nullptr;
    int txt_cache_B_ = 0;
    int txt_cache_L_ = 0;
    bool rope_dit_cache_valid_ = false;
    int rope_dit_cache_H32_ = 0;
    int rope_dit_cache_W32_ = 0;
    mutable uint64_t model_graph_epoch_ = 0;

    DeviceBuffer<bf16> act_z_final_, act_img_out32_;
    DeviceBuffer<bf16> act_up_conv_, act_up_shuf_, act_skip_cat_, act_skip_norm_, act_skip_out_;
    DeviceBuffer<float> act_skip_rstd_;
    std::vector<ConvNeXtBlockAct> act_dec_conv_;
    std::vector<DeviceBuffer<bf16>> act_dec_conv_inputs_;  // Used when grad_checkpoint_convnext
    DeviceBuffer<bf16> act_dec_out_, act_out_mod_, act_out_col_, act_out_conv_;
    DeviceBuffer<float> act_out_rstd_;

    // Auxiliary head cached activations
    DeviceBuffer<bf16> act_repa_in_, act_repa_up_, act_repa_shuf_, act_repa_silu_;
    DeviceBuffer<bf16> act_distill_tap0_, act_distill_tap1_;
    DeviceBuffer<bf16> act_disc_pooled_;
};

}  // namespace udit
