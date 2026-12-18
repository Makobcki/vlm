#pragma once

/**
 * @file udit_c_api.h
 * @brief Stable extern "C" ABI exported by libudit_sm120f.so for Python ctypes integration.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UDiTHandle UDiTHandle;
typedef struct UDiTShardHandle UDiTShardHandle;

typedef struct UDiTCBudget {
    uint64_t stem_and_out;
    uint64_t down_up_skip;
    uint64_t convnext_enc_dec;
    uint64_t core_dit;
    uint64_t text_branch;
    uint64_t conditioning;
    uint64_t aux_train_heads;
    uint64_t backbone_total;
    uint64_t muon_params;
    uint64_t adamw_params;
    double gmac_1024_l256;
    double gmac_1024_l128;
} UDiTCBudget;

typedef struct UDiTCStepMetrics {
    float total_loss;
    float rf_loss;
    float repa_loss;
    float teacher_v_loss;
    float feat_64_loss;
    float dmd_loss;
    float critic_loss;
    float grad_norm;
    double step_ms;
} UDiTCStepMetrics;

/** @brief Create engine from JSON config string (nullptr uses canonical 0.4B defaults). */
UDiTHandle* udit_create(const char* config_json, int device_id, int allocate_train_state,
                        int allocate_aux_heads);

/** @brief Destroy engine and release GPU resources. */
void udit_destroy(UDiTHandle* handle);

/** @brief Retrieve last error string (thread-local). */
const char* udit_last_error(void);

/** @brief Query exact parameter counts and theoretical GMACs. */
int udit_get_budget(UDiTHandle* handle, UDiTCBudget* out_budget);

/** @brief Verify all RFC zero-init invariants (returns 1 if valid, 0 otherwise). */
int udit_verify_zero_init(UDiTHandle* handle);

/**
 * @brief Run single forward pass from host FP32 buffers (converted to BF16 on GPU).
 *        x_t_f32: [B, 32, H/8, W/8], t_f32: [B], txt_f32: [B, L, d_txt], mask_u8: [B, L]
 *        v_out_f32: [B, 32, H/8, W/8]
 */
int udit_forward_f32(UDiTHandle* handle, const float* x_t_f32, const float* t_f32,
                     const float* txt_f32, const uint8_t* mask_u8, int B, int L, int H, int W,
                     float* v_out_f32);

/**
 * @brief Run 4-NFE (or arbitrary N-step) Euler Rectified Flow sampling from host buffers.
 */
int udit_sample_euler_f32(UDiTHandle* handle, const float* txt_f32, const uint8_t* mask_u8,
                          const float* txt_uncond_f32, const uint8_t* mask_uncond_u8, int B, int L,
                          int H, int W, int nfe_steps, float shift_alpha, float cfg_scale,
                          float* latent_out_f32);

/**
 * @brief Run single forward pass directly on host BF16 (uint16_t) buffers (no FP32 conversion).
 */
int udit_forward_bf16(UDiTHandle* handle, const uint16_t* x_t_bf16, const float* t_f32,
                      const uint16_t* txt_bf16, const uint8_t* mask_u8, int B, int L, int H, int W,
                      uint16_t* v_out_bf16);

/**
 * @brief Run 4-NFE (or arbitrary N-step) Euler Rectified Flow sampling directly on BF16 buffers.
 */
int udit_sample_euler_bf16(UDiTHandle* handle, const uint16_t* txt_bf16, const uint8_t* mask_u8,
                           const uint16_t* txt_uncond_bf16, const uint8_t* mask_uncond_u8, int B,
                           int L, int H, int W, int nfe_steps, float shift_alpha, float cfg_scale,
                           uint16_t* latent_out_bf16);

/** @brief Open/close a persistent mmap-backed .uditshard reader handle. */
UDiTShardHandle* udit_shard_open(const char* shard_path);
void udit_shard_close(UDiTShardHandle* shard);
int udit_shard_num_samples(UDiTShardHandle* shard);

/**
 * @brief Run one Stage 1/2 training step on a shard batch (caches ShardDatasetReader by path).
 */
int udit_train_shard_step(UDiTHandle* handle, const char* shard_path, int start_idx, int batch_size,
                          int step_idx, UDiTCStepMetrics* out_metrics);

/**
 * @brief Run multiple training steps in C++ with async double-buffered shard prefetch & grad_accum.
 */
int udit_train_shard_steps(UDiTHandle* handle, UDiTShardHandle* shard, int start_step,
                           int num_steps, int batch_size, int grad_accum, int overfit_samples,
                           int log_every, UDiTCStepMetrics* out_last_metrics);

/** @brief Save/load native binary .udit checkpoint. */
int udit_save_checkpoint(UDiTHandle* handle, const char* path, int use_ema, int include_aux);
int udit_load_checkpoint(UDiTHandle* handle, const char* path);

#ifdef __cplusplus
}
#endif
