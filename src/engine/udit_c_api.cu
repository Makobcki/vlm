/**
 * @file udit_c_api.cu
 * @brief C ABI wrapper implementation exported by libudit_sm120f.so for Python ctypes:
 *        persistent stream-bound device buffers, native BF16 entrypoints, cached mmap shard
 *        handles, and multi-step async double-buffered C++ training loops.
 */

#include "udit_c_api.h"
#include "udit_ops_train.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <vector>

static_assert(sizeof(udit::bf16) == sizeof(uint16_t), "bf16 must be 16-bit");

struct UDiTShardHandle {
    std::unique_ptr<udit::ShardDatasetReader> reader;
};

struct UDiTHandle {
    std::unique_ptr<udit::CudaContext> ctx;
    std::unique_ptr<udit::UDiTModel> model;
    std::unique_ptr<udit::UDiTTrainer> trainer;

    // Cached shard reader + batch for udit_train_shard_step()
    std::string cached_shard_path;
    std::unique_ptr<udit::ShardDatasetReader> cached_shard;
    udit::TrainingBatch cached_batch;

    // Persistent stream-bound buffers for forward/sample calls (zero per-call allocs)
    udit::DeviceBuffer<udit::bf16> d_lat;
    udit::DeviceBuffer<udit::bf16> d_txt;
    udit::DeviceBuffer<udit::bf16> d_txt_u;
    udit::DeviceBuffer<udit::bf16> d_lat_out;
    udit::DeviceBuffer<float> d_t;
    udit::DeviceBuffer<uint8_t> d_mask;
    udit::DeviceBuffer<uint8_t> d_mask_u;
    udit::ForwardOutputs fwd_out;
    uint32_t txt_slot_toggle = 0;

    // Reusable host conversion staging for FP32 C ABI functions
    std::vector<udit::bf16> h_lat_tmp;
    std::vector<udit::bf16> h_txt_tmp;
    std::vector<udit::bf16> h_tu_tmp;
    std::vector<udit::bf16> h_out_tmp;

    udit::UDiTTrainer& ensure_trainer() {
        if (!trainer) {
            trainer = std::make_unique<udit::UDiTTrainer>(*model);
        }
        return *trainer;
    }
};

namespace {

thread_local std::string g_last_error;

void set_err(const std::string& msg) { g_last_error = msg; }

void f32_to_bf16_vec(const float* src, size_t n, std::vector<udit::bf16>& dst) {
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) dst[i] = udit::f32_to_bf16(src[i]);
}

void bf16_to_f32_arr(const udit::bf16* src, size_t n, float* dst) {
    for (size_t i = 0; i < n; ++i) dst[i] = udit::bf16_to_f32(src[i]);
}

void fill_c_metrics(const udit::TrainStepMetrics& src, UDiTCStepMetrics* dst) {
    if (!dst) return;
    dst->total_loss = src.total_loss;
    dst->rf_loss = src.rf_loss;
    dst->repa_loss = src.repa_loss;
    dst->teacher_v_loss = src.teacher_v_loss;
    dst->feat_64_loss = src.feat_64_loss;
    dst->dmd_loss = src.dmd_loss;
    dst->critic_loss = src.critic_loss;
    dst->grad_norm = src.grad_norm;
    dst->step_ms = src.step_ms;
}

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;
    ScopedCudaEvent() { UDIT_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); }
    ~ScopedCudaEvent() {
        if (ev) cudaEventDestroy(ev);
    }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

struct StreamSyncOnExit {
    udit::CudaContext& ctx;
    explicit StreamSyncOnExit(udit::CudaContext& c) : ctx(c) {}
    ~StreamSyncOnExit() {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
        if (ctx.copy_stream) cudaStreamSynchronize(ctx.copy_stream);
    }
    StreamSyncOnExit(const StreamSyncOnExit&) = delete;
    StreamSyncOnExit& operator=(const StreamSyncOnExit&) = delete;
};

bool validate_spatial_dims(const udit::UDiTConfig& cfg, int B, int L, int H, int W,
                           const char* fn_name) {
    if (B <= 0) {
        set_err(std::string(fn_name) + ": B must be > 0");
        return false;
    }
    if (L <= 0 || L > cfg.max_text_len) {
        set_err(std::string(fn_name) + ": L must be in [1, max_text_len]");
        return false;
    }
    if (H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0) {
        set_err(std::string(fn_name) + ": H and W must be positive multiples of 32");
        return false;
    }
    return true;
}

}  // namespace

extern "C" {

const char* udit_last_error(void) { return g_last_error.c_str(); }

UDiTHandle* udit_create(const char* config_json, int device_id, int allocate_train_state,
                        int allocate_aux_heads) {
    try {
        udit::UDiTConfig cfg = (config_json && config_json[0] != '\0')
                                   ? udit::UDiTConfig::from_json_string(config_json)
                                   : udit::UDiTConfig::canonical_0_4b();
        auto h = std::make_unique<UDiTHandle>();
        h->ctx = std::make_unique<udit::CudaContext>(device_id);
        h->model = std::make_unique<udit::UDiTModel>(*h->ctx, cfg, allocate_train_state != 0,
                                                     allocate_aux_heads != 0);
        // Lazy-create UDiTTrainer for inference-only handles to save memory when unused
        if (allocate_train_state != 0) {
            h->trainer = std::make_unique<udit::UDiTTrainer>(*h->model);
        }
        return h.release();
    } catch (const std::exception& e) {
        set_err(e.what());
        return nullptr;
    } catch (...) {
        set_err("Unknown C++ exception in udit_create");
        return nullptr;
    }
}

void udit_destroy(UDiTHandle* handle) {
    try {
        delete handle;
    } catch (...) {
    }
}

int udit_get_budget(UDiTHandle* handle, UDiTCBudget* out_budget) {
    if (!handle || !out_budget) {
        set_err("Null pointer passed to udit_get_budget");
        return -1;
    }
    try {
        auto r = handle->model->audit_parameter_budget();
        out_budget->stem_and_out = r.stem_and_out;
        out_budget->down_up_skip = r.down_up_skip;
        out_budget->convnext_enc_dec = r.convnext_enc_dec;
        out_budget->core_dit = r.core_dit;
        out_budget->text_branch = r.text_branch;
        out_budget->conditioning = r.conditioning;
        out_budget->aux_train_heads = r.aux_train_heads;
        out_budget->backbone_total = r.backbone_total;
        out_budget->muon_params = r.muon_params;
        out_budget->adamw_params = r.adamw_params;
        out_budget->gmac_1024_l256 = r.gmac_1024_l256;
        out_budget->gmac_1024_l128 = r.gmac_1024_l128;
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_get_budget");
        return -1;
    }
}

int udit_verify_zero_init(UDiTHandle* handle) {
    if (!handle) {
        set_err("Null handle");
        return 0;
    }
    try {
        std::string msg;
        bool ok = handle->model->verify_zero_init_invariants(&msg);
        if (!ok) set_err(msg);
        return ok ? 1 : 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return 0;
    } catch (...) {
        set_err("Unknown C++ exception in udit_verify_zero_init");
        return 0;
    }
}

int udit_forward_bf16(UDiTHandle* handle, const uint16_t* x_t_bf16, const float* t_f32,
                      const uint16_t* txt_bf16, const uint8_t* mask_u8, int B, int L, int H, int W,
                      uint16_t* v_out_bf16) {
    if (!handle || !x_t_bf16 || !t_f32 || !txt_bf16 || !v_out_bf16) {
        set_err("Null pointer passed to udit_forward_bf16");
        return -1;
    }
    try {
        const auto& cfg = handle->model->config();
        if (!validate_spatial_dims(cfg, B, L, H, W, "udit_forward_bf16")) {
            return -1;
        }
        const size_t lat_n = static_cast<size_t>(B) * cfg.latent_channels * (H / 8) * (W / 8);
        const size_t txt_n = static_cast<size_t>(B) * L * cfg.d_txt;
        cudaStream_t stream = handle->ctx->stream;

        handle->d_lat.copy_from_host(reinterpret_cast<const udit::bf16*>(x_t_bf16), lat_n, stream);
        // Alternating 256B-aligned offset avoids stale text-cache hits across separate API calls
        const size_t txt_off = ((handle->txt_slot_toggle++ & 1U) != 0U) ? 128ULL : 0ULL;
        handle->d_txt.resize(txt_n + 128ULL, stream);
        udit::bf16* d_txt_ptr = handle->d_txt.data() + txt_off;
        UDIT_CUDA_CHECK(cudaMemcpyAsync(d_txt_ptr, txt_bf16, txt_n * sizeof(udit::bf16),
                                        cudaMemcpyHostToDevice, stream));
        handle->d_t.copy_from_host(t_f32, static_cast<size_t>(B), stream);
        if (mask_u8) {
            handle->d_mask.copy_from_host(mask_u8, static_cast<size_t>(B) * L, stream);
        }

        handle->model->forward(handle->d_lat.data(), handle->d_t.data(), d_txt_ptr,
                               mask_u8 ? handle->d_mask.data() : nullptr, B, L, H, W,
                               handle->fwd_out, false, false, false, false);

        handle->fwd_out.v_pred.copy_to_host(reinterpret_cast<udit::bf16*>(v_out_bf16), lat_n,
                                            stream);
        handle->ctx->sync();
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_forward_bf16");
        return -1;
    }
}

int udit_forward_f32(UDiTHandle* handle, const float* x_t_f32, const float* t_f32,
                     const float* txt_f32, const uint8_t* mask_u8, int B, int L, int H, int W,
                     float* v_out_f32) {
    if (!handle || !x_t_f32 || !t_f32 || !txt_f32 || !v_out_f32) {
        set_err("Null pointer passed to udit_forward_f32");
        return -1;
    }
    try {
        const auto& cfg = handle->model->config();
        if (!validate_spatial_dims(cfg, B, L, H, W, "udit_forward_f32")) {
            return -1;
        }
        const size_t lat_n = static_cast<size_t>(B) * cfg.latent_channels * (H / 8) * (W / 8);
        const size_t txt_n = static_cast<size_t>(B) * L * cfg.d_txt;

        f32_to_bf16_vec(x_t_f32, lat_n, handle->h_lat_tmp);
        f32_to_bf16_vec(txt_f32, txt_n, handle->h_txt_tmp);
        handle->h_out_tmp.resize(lat_n);

        int rc = udit_forward_bf16(handle, reinterpret_cast<const uint16_t*>(handle->h_lat_tmp.data()),
                                   t_f32,
                                   reinterpret_cast<const uint16_t*>(handle->h_txt_tmp.data()),
                                   mask_u8, B, L, H, W,
                                   reinterpret_cast<uint16_t*>(handle->h_out_tmp.data()));
        if (rc != 0) return rc;
        bf16_to_f32_arr(handle->h_out_tmp.data(), lat_n, v_out_f32);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_forward_f32");
        return -1;
    }
}

int udit_sample_euler_bf16(UDiTHandle* handle, const uint16_t* txt_bf16, const uint8_t* mask_u8,
                           const uint16_t* txt_uncond_bf16, const uint8_t* mask_uncond_u8, int B,
                           int L, int H, int W, int nfe_steps, float shift_alpha, float cfg_scale,
                           uint16_t* latent_out_bf16) {
    if (!handle || !txt_bf16 || !latent_out_bf16) {
        set_err("Null pointer passed to udit_sample_euler_bf16");
        return -1;
    }
    try {
        const auto& cfg = handle->model->config();
        if (!validate_spatial_dims(cfg, B, L, H, W, "udit_sample_euler_bf16")) {
            return -1;
        }
        if (nfe_steps < 0) {
            set_err("udit_sample_euler_bf16: nfe_steps must be >= 0");
            return -1;
        }
        if (nfe_steps > 0 && !(shift_alpha > 0.0f && std::isfinite(shift_alpha))) {
            set_err("udit_sample_euler_bf16: shift_alpha must be finite and > 0");
            return -1;
        }
        const size_t lat_n = static_cast<size_t>(B) * cfg.latent_channels * (H / 8) * (W / 8);
        const size_t txt_n = static_cast<size_t>(B) * L * cfg.d_txt;
        cudaStream_t stream = handle->ctx->stream;

        // Fixed pointer across all NFE steps of this call (enables text cache), toggled per call
        const size_t txt_off = ((handle->txt_slot_toggle++ & 1U) != 0U) ? 128ULL : 0ULL;
        handle->d_txt.resize(txt_n + 128ULL, stream);
        udit::bf16* d_txt_ptr = handle->d_txt.data() + txt_off;
        UDIT_CUDA_CHECK(cudaMemcpyAsync(d_txt_ptr, txt_bf16, txt_n * sizeof(udit::bf16),
                                        cudaMemcpyHostToDevice, stream));

        if (mask_u8) {
            handle->d_mask.copy_from_host(mask_u8, static_cast<size_t>(B) * L, stream);
        }
        if (txt_uncond_bf16) {
            handle->d_txt_u.copy_from_host(reinterpret_cast<const udit::bf16*>(txt_uncond_bf16),
                                           txt_n, stream);
        }
        if (mask_uncond_u8) {
            handle->d_mask_u.copy_from_host(mask_uncond_u8, static_cast<size_t>(B) * L, stream);
        }

        handle->ensure_trainer().sample_euler_rf(
            d_txt_ptr, mask_u8 ? handle->d_mask.data() : nullptr,
            txt_uncond_bf16 ? handle->d_txt_u.data() : nullptr,
            mask_uncond_u8 ? handle->d_mask_u.data() : nullptr, B, L, H, W, nfe_steps, shift_alpha,
            cfg_scale, handle->d_lat_out);

        handle->d_lat_out.copy_to_host(reinterpret_cast<udit::bf16*>(latent_out_bf16), lat_n,
                                       stream);
        handle->ctx->sync();
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_sample_euler_bf16");
        return -1;
    }
}

int udit_sample_euler_f32(UDiTHandle* handle, const float* txt_f32, const uint8_t* mask_u8,
                          const float* txt_uncond_f32, const uint8_t* mask_uncond_u8, int B, int L,
                          int H, int W, int nfe_steps, float shift_alpha, float cfg_scale,
                          float* latent_out_f32) {
    if (!handle || !txt_f32 || !latent_out_f32) {
        set_err("Null pointer passed to udit_sample_euler_f32");
        return -1;
    }
    try {
        const auto& cfg = handle->model->config();
        if (!validate_spatial_dims(cfg, B, L, H, W, "udit_sample_euler_f32")) {
            return -1;
        }
        if (nfe_steps < 0) {
            set_err("udit_sample_euler_f32: nfe_steps must be >= 0");
            return -1;
        }
        if (nfe_steps > 0 && !(shift_alpha > 0.0f && std::isfinite(shift_alpha))) {
            set_err("udit_sample_euler_f32: shift_alpha must be finite and > 0");
            return -1;
        }
        const size_t lat_n = static_cast<size_t>(B) * cfg.latent_channels * (H / 8) * (W / 8);
        const size_t txt_n = static_cast<size_t>(B) * L * cfg.d_txt;

        f32_to_bf16_vec(txt_f32, txt_n, handle->h_txt_tmp);
        const uint16_t* tu_ptr = nullptr;
        if (txt_uncond_f32) {
            f32_to_bf16_vec(txt_uncond_f32, txt_n, handle->h_tu_tmp);
            tu_ptr = reinterpret_cast<const uint16_t*>(handle->h_tu_tmp.data());
        }
        handle->h_out_tmp.resize(lat_n);

        int rc = udit_sample_euler_bf16(
            handle, reinterpret_cast<const uint16_t*>(handle->h_txt_tmp.data()), mask_u8, tu_ptr,
            mask_uncond_u8, B, L, H, W, nfe_steps, shift_alpha, cfg_scale,
            reinterpret_cast<uint16_t*>(handle->h_out_tmp.data()));
        if (rc != 0) return rc;
        bf16_to_f32_arr(handle->h_out_tmp.data(), lat_n, latent_out_f32);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_sample_euler_f32");
        return -1;
    }
}

UDiTShardHandle* udit_shard_open(const char* shard_path) {
    if (!shard_path || shard_path[0] == '\0') {
        set_err("Null or empty shard_path passed to udit_shard_open");
        return nullptr;
    }
    try {
        auto s = std::make_unique<UDiTShardHandle>();
        s->reader = std::make_unique<udit::ShardDatasetReader>(shard_path);
        return s.release();
    } catch (const std::exception& e) {
        set_err(e.what());
        return nullptr;
    } catch (...) {
        set_err("Unknown C++ exception in udit_shard_open");
        return nullptr;
    }
}

void udit_shard_close(UDiTShardHandle* shard) {
    try {
        delete shard;
    } catch (...) {
    }
}

int udit_shard_num_samples(UDiTShardHandle* shard) {
    if (!shard || !shard->reader) {
        set_err("Null shard handle passed to udit_shard_num_samples");
        return -1;
    }
    return shard->reader->num_samples();
}

int udit_train_shard_step(UDiTHandle* handle, const char* shard_path, int start_idx, int batch_size,
                          int step_idx, UDiTCStepMetrics* out_metrics) {
    if (!handle || !shard_path || shard_path[0] == '\0' || !out_metrics) {
        set_err("Null or empty pointer passed to udit_train_shard_step");
        return -1;
    }
    if (batch_size <= 0) {
        set_err("batch_size must be positive in udit_train_shard_step");
        return -1;
    }
    try {
        std::string sp(shard_path);
        if (!handle->cached_shard || handle->cached_shard_path != sp) {
            handle->cached_shard = std::make_unique<udit::ShardDatasetReader>(sp);
            handle->cached_shard_path = sp;
        }
        handle->cached_shard->read_batch(*handle->ctx, start_idx, batch_size, handle->cached_batch);

        const auto& cfg = handle->model->config();
        auto& trainer = handle->ensure_trainer();
        udit::TrainStepMetrics m{};
        if (cfg.stage == udit::TrainStage::STAGE3_HIGHRES_DISTILL_1024) {
            m = trainer.step_stage3_distill(handle->cached_batch, step_idx);
        } else if (cfg.stage == udit::TrainStage::STAGE4_DMD2_1024) {
            set_err("Stage 4 DMD2 requires teacher and critic models; use C++ step_stage4_dmd2");
            return -1;
        } else {
            m = trainer.step_stage1_2(handle->cached_batch, step_idx);
        }
        fill_c_metrics(m, out_metrics);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_train_shard_step");
        return -1;
    }
}

int udit_train_shard_steps(UDiTHandle* handle, UDiTShardHandle* shard, int start_step,
                           int num_steps, int batch_size, int grad_accum, int overfit_samples,
                           int log_every, UDiTCStepMetrics* out_last_metrics) {
    if (!handle || !shard || !shard->reader) {
        set_err("Null handle or shard passed to udit_train_shard_steps");
        return -1;
    }
    if (num_steps <= 0 || batch_size <= 0) {
        set_err("num_steps and batch_size must be positive in udit_train_shard_steps");
        return -1;
    }
    try {
        auto& ctx = *handle->ctx;
        auto& trainer = handle->ensure_trainer();
        auto& reader = *shard->reader;
        const auto& cfg = handle->model->config();

        if (cfg.stage == udit::TrainStage::STAGE4_DMD2_1024) {
            set_err("Stage 4 DMD2 requires teacher and critic models; cannot run in single-model loop");
            return -1;
        }
        const bool is_stage3 = (cfg.stage == udit::TrainStage::STAGE3_HIGHRES_DISTILL_1024);
        const int accum = std::max(1, grad_accum);
        const int log_iv = std::max(1, log_every);
        const float inv_accum = 1.0f / static_cast<float>(accum);
        const int total_micros = num_steps * accum;
        const int base_micro = std::max(0, start_step - 1) * accum;

        udit::TrainingBatch batches[2];
        ScopedCudaEvent slot_compute_done[2];
        StreamSyncOnExit sync_guard{ctx};
        bool slot_used[2] = {false, false};

        auto t_run0 = std::chrono::high_resolution_clock::now();

        // Prefetch first micro-batch into slot 0
        reader.prefetch_batch_async(ctx, base_micro * batch_size, batch_size, batches[0], 0,
                                    overfit_samples, 0);

        udit::TrainStepMetrics last_m{};
        for (int step_off = 0; step_off < num_steps; ++step_off) {
            const int step_num = start_step + step_off;
            const bool is_last = (step_off == num_steps - 1);
            const bool should_sync = is_last || (step_off == 0) || ((step_num % log_iv) == 0);

            for (int a = 0; a < accum; ++a) {
                const int m_idx = step_off * accum + a;
                const int cur_slot = m_idx & 1;
                const int next_slot = cur_slot ^ 1;

                reader.wait_prefetch_on_compute(ctx, cur_slot);

                if (m_idx + 1 < total_micros) {
                    if (slot_used[next_slot]) {
                        UDIT_CUDA_CHECK(cudaStreamWaitEvent(ctx.copy_stream,
                                                            slot_compute_done[next_slot].ev, 0));
                    }
                    reader.prefetch_batch_async(ctx, (base_micro + m_idx + 1) * batch_size,
                                                batch_size, batches[next_slot], next_slot,
                                                overfit_samples, 0);
                }

                const bool zero_before = (a == 0);
                const bool apply_opt = (a == accum - 1);
                const bool sync_now = apply_opt && should_sync;

                udit::TrainStepMetrics m{};
                if (is_stage3) {
                    m = trainer.step_stage3_distill(batches[cur_slot], step_num, -1.0f, zero_before,
                                                    apply_opt, inv_accum, sync_now);
                } else {
                    m = trainer.step_stage1_2(batches[cur_slot], step_num, nullptr, nullptr,
                                              zero_before, apply_opt, inv_accum, sync_now);
                }

                UDIT_CUDA_CHECK(cudaEventRecord(slot_compute_done[cur_slot].ev, ctx.stream));
                slot_used[cur_slot] = true;

                if (apply_opt) {
                    last_m = m;
                }
            }
        }

        ctx.sync();
        auto t_run1 = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t_run1 - t_run0).count();
        last_m.step_ms = total_ms / static_cast<double>(num_steps);
        fill_c_metrics(last_m, out_last_metrics);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_train_shard_steps");
        return -1;
    }
}

int udit_save_checkpoint(UDiTHandle* handle, const char* path, int use_ema, int include_aux) {
    if (!handle || !path || path[0] == '\0') {
        set_err("Null or empty pointer passed to udit_save_checkpoint");
        return -1;
    }
    try {
        handle->model->save_checkpoint(path, use_ema != 0, include_aux != 0);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_save_checkpoint");
        return -1;
    }
}

int udit_load_checkpoint(UDiTHandle* handle, const char* path) {
    if (!handle || !path || path[0] == '\0') {
        set_err("Null or empty pointer passed to udit_load_checkpoint");
        return -1;
    }
    try {
        handle->model->load_checkpoint(path);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    } catch (...) {
        set_err("Unknown C++ exception in udit_load_checkpoint");
        return -1;
    }
}

}  // extern "C"
