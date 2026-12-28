#pragma once

/**
 * @file udit_ops_train.h
 * @brief Stage 1-4 training/distillation engine, DMD2 4-NFE & CFG sampler,
 *        and binary .uditshard dataset loader.
 */

#include "udit_model.h"

#include <string>
#include <vector>

namespace udit {

/** @brief Per-step metrics returned by Stage 1-4 training steps. */
struct TrainStepMetrics {
    float total_loss = 0.0f;
    float rf_loss = 0.0f;
    float repa_loss = 0.0f;
    float teacher_v_loss = 0.0f;
    float feat_64_loss = 0.0f;
    float dmd_loss = 0.0f;
    float critic_loss = 0.0f;
    float grad_norm = 0.0f;
    double step_ms = 0.0;
};

/** @brief Batch of pre-cached latent & conditioning tensors for one training step. */
struct TrainingBatch {
    int B = 1;
    int L = 128;
    int H = 256;
    int W = 256;

    DeviceBuffer<bf16> x0_latent;       ///< [B, 32, H/8, W/8] NCHW clean FLUX.2 latent
    DeviceBuffer<bf16> txt_hidden;      ///< [B, L, d_txt] frozen Qwen3.5-0.8B hidden_states[-2]
    DeviceBuffer<uint8_t> text_mask;    ///< [B, L] valid token mask (0 = pad)
    DeviceBuffer<bf16> dino_features;   ///< Optional [B, H/16, W/16, d_dino] (Stage 1/2/3 REPA)
    DeviceBuffer<bf16> teacher_v;       ///< Optional [B, 32, H/8, W/8] (Stage 3 velocity target)
    DeviceBuffer<bf16> teacher_feat0;   ///< Optional [B, H/16, W/16, d_teacher] (Stage 3 tap 3)
    DeviceBuffer<bf16> teacher_feat1;   ///< Optional [B, H/16, W/16, d_teacher] (Stage 3 tap 7)
};

/** @brief Binary .uditshard dataset reader written by scripts/build_dataset_cache.py. */
class ShardDatasetReader {
public:
    explicit ShardDatasetReader(const std::string& shard_path);
    ~ShardDatasetReader();

    ShardDatasetReader(const ShardDatasetReader&) = delete;
    ShardDatasetReader& operator=(const ShardDatasetReader&) = delete;

    int num_samples() const { return num_samples_; }
    int height() const { return height_; }
    int width() const { return width_; }
    int text_len() const { return text_len_; }
    int d_txt() const { return d_txt_; }
    int d_dino() const { return d_dino_; }
    int d_teacher() const { return d_teacher_; }
    const std::string& path() const { return path_; }

    /** @brief Read batch using persistent pinned staging buffers + async H2D on copy_stream. */
    void read_batch(CudaContext& ctx, int start_idx, int batch_size, TrainingBatch& out,
                    int sample_limit = 0);

    /** @brief Enqueue async H2D prefetch into `out` on ctx.copy_stream (no host sync). */
    void prefetch_batch_async(CudaContext& ctx, int start_idx, int batch_size, TrainingBatch& out,
                              int slot, int sample_limit = 0, uint64_t shuffle_seed = 0);

    /** @brief Make ctx.stream wait for the prefetched slot's H2D copy event. */
    void wait_prefetch_on_compute(CudaContext& ctx, int slot);

private:
    std::string path_;
    int num_samples_ = 0;
    int latent_c_ = 32;
    int height_ = 256;
    int width_ = 256;
    int text_len_ = 128;
    int d_txt_ = 1024;
    int d_dino_ = 0;
    int d_teacher_ = 0;
    uint64_t data_offset_ = 0;
    size_t sample_bytes_ = 0;

    // Zero-copy mmap view of shard payload (fallback to raw_data_ if mmap unavailable)
    int fd_ = -1;
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t* payload_ptr_ = nullptr;
    std::vector<uint8_t> raw_data_;

    // Double-buffered pinned host staging + copy-completion events
    PinnedHostBuffer<bf16> pin_lat_[2];
    PinnedHostBuffer<bf16> pin_txt_[2];
    PinnedHostBuffer<uint8_t> pin_mask_[2];
    PinnedHostBuffer<bf16> pin_dino_[2];
    PinnedHostBuffer<bf16> pin_tv_[2];
    PinnedHostBuffer<bf16> pin_tf0_[2];
    PinnedHostBuffer<bf16> pin_tf1_[2];
    cudaEvent_t copy_done_[2] = {nullptr, nullptr};
    cudaEvent_t compute_sync_event_ = nullptr;
};

/**
 * @brief High-level trainer implementing RFC Section 4 Stages 1-4 and 4-NFE / CFG inference.
 */
class UDiTTrainer {
public:
    explicit UDiTTrainer(UDiTModel& model);
    ~UDiTTrainer();

    /**
     * @brief Stage 1 (256px warmup) & Stage 2 (512px pretrain): L_RF + lambda_repa * L_REPA.
     *        Supports gradient accumulation via zero_grad_before / apply_optimizer / inv_accum_scale.
     */
    TrainStepMetrics step_stage1_2(const TrainingBatch& batch, int step_idx,
                                   const float* fixed_t_opt = nullptr,
                                   const bf16* fixed_eps_opt = nullptr,
                                   bool zero_grad_before = true, bool apply_optimizer = true,
                                   float inv_accum_scale = 1.0f, bool sync_metrics = true);

    /** @brief Stage 3 (1024px high-res + FLUX.2-klein-4B distillation): RF + teacher_v + feat_64. */
    TrainStepMetrics step_stage3_distill(const TrainingBatch& batch, int step_idx,
                                         float repa_weight_override = -1.0f,
                                         bool zero_grad_before = true, bool apply_optimizer = true,
                                         float inv_accum_scale = 1.0f, bool sync_metrics = true);

    /**
     * @brief Stage 4 (1024px DMD2 step reduction to 4 NFE CFG-free).
     *        Uses real frozen teacher (with CFG) + trainable fake velocity critic (TTUR).
     */
    TrainStepMetrics step_stage4_dmd2(const TrainingBatch& batch, UDiTModel& real_teacher,
                                      UDiTModel& fake_critic, int step_idx);

    /**
     * @brief Euler Rectified Flow sampler (4 NFE CFG-free for DMD2, or N steps with CFG).
     */
    void sample_euler_rf(const bf16* txt_hidden, const uint8_t* text_mask,
                         const bf16* txt_uncond_opt, const uint8_t* mask_uncond_opt, int B, int L,
                         int H, int W, int nfe_steps, float shift_alpha, float cfg_scale,
                         DeviceBuffer<bf16>& latent_out, const bf16* init_noise_opt = nullptr);

private:
    struct SampleGraphKey {
        int B = 0;
        int L = 0;
        int H = 0;
        int W = 0;
        bool use_cfg = false;
        bool has_mask = false;
        uint32_t cfg_scale_bits = 0;
        int precision = 0;
        bool looped = false;
        uint64_t model_epoch = 0;
        uint64_t ctx_alloc_epoch = 0;
        const void* latent_ptr = nullptr;
        const void* step_v_pred_ptr = nullptr;
        const void* mask_ptr = nullptr;
        const void* t_buf_ptr = nullptr;
        const void* cfg_x_ptr = nullptr;
        const void* cfg_v_comb_ptr = nullptr;
        const void* d_t_sched_ptr = nullptr;
        const void* d_dt_sched_ptr = nullptr;
        const void* d_graph_step_ptr = nullptr;

        bool operator==(const SampleGraphKey& o) const {
            return B == o.B && L == o.L && H == o.H && W == o.W && use_cfg == o.use_cfg &&
                   has_mask == o.has_mask && cfg_scale_bits == o.cfg_scale_bits &&
                   precision == o.precision && looped == o.looped &&
                   model_epoch == o.model_epoch && ctx_alloc_epoch == o.ctx_alloc_epoch &&
                   latent_ptr == o.latent_ptr && step_v_pred_ptr == o.step_v_pred_ptr &&
                   mask_ptr == o.mask_ptr && t_buf_ptr == o.t_buf_ptr &&
                   cfg_x_ptr == o.cfg_x_ptr && cfg_v_comb_ptr == o.cfg_v_comb_ptr &&
                   d_t_sched_ptr == o.d_t_sched_ptr && d_dt_sched_ptr == o.d_dt_sched_ptr &&
                   d_graph_step_ptr == o.d_graph_step_ptr;
        }
    };

    void invalidate_sample_graph();
    void fill_gaussian_bf16(DeviceBuffer<bf16>& buf, size_t count);

    UDiTModel& model_;
    CudaContext& ctx_;
    DeviceBuffer<float> f32_rng_tmp_;
    DeviceBuffer<float> t_buf_;
    DeviceBuffer<bf16> eps_buf_;
    DeviceBuffer<bf16> x_t_buf_;
    DeviceBuffer<bf16> v_target_buf_;
    DeviceBuffer<bf16> dv_pred_buf_;
    DeviceBuffer<bf16> drepa_buf_;
    DeviceBuffer<bf16> dfeat0_buf_;
    DeviceBuffer<bf16> dfeat1_buf_;
    DeviceBuffer<uint8_t> dropped_mask_buf_;
    DeviceBuffer<uint8_t> sample_mask_buf_;
    DeviceBuffer<bf16> cfg_x_buf_, cfg_txt_buf_, cfg_v_comb_;
    DeviceBuffer<uint8_t> cfg_mask_buf_;
    DeviceBuffer<float> cfg_t_buf_;
    DeviceBuffer<float> d_t_sched_, d_dt_sched_;
    DeviceBuffer<int> d_graph_step_;
    cudaGraphExec_t sample_graph_exec_ = nullptr;
    SampleGraphKey sample_graph_key_{};
    bool sample_graph_valid_ = false;
    DeviceBuffer<bf16> dmd_z_roll_, dmd_x0_hat_, dmd_dx0_hat_, dmd_dlogit_, dmd_zero_dv_;
    DeviceBuffer<bf16> dmd_dx_t_gan_, dmd_dv_gan_, dmd_dfake_v_, dmd_dlogit_fake_;
    DeviceBuffer<bf16> dmd_x_t_real_, dmd_v_dummy_, dmd_dlogit_real_;
    DeviceBuffer<float> dmd_t_step_dev_;
    ForwardOutputs fwd_out_, step_out_, real_out_, fake_out_, real_disc_out_;
    uint64_t cfg_dropout_counter_ = 0;
};

}  // namespace udit
