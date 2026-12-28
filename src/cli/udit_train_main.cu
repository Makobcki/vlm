/**
 * @file udit_train_main.cu
 * @brief Native CUDA 13.4 CLI trainer for U-DiT-0.4B (Stages 1-3, async double-buffered
 *        shard prefetch, gradient accumulation, deferred sync, synthetic benchmark, budget audit).
 */

#include "udit_ops_train.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_help() {
    std::cout
        << "Usage: udit_train [options]\n"
        << "Options:\n"
        << "  --config <path>          JSON stage config (e.g. config/stage1_warmup_256.json)\n"
        << "  --shard <path>           Binary .uditshard dataset file\n"
        << "  --synthetic              Run synthetic GPU training benchmark without shard file\n"
        << "  --steps <N>              Number of optimizer steps (default: 5)\n"
        << "  --batch <B>              Micro-batch size (default: 1)\n"
        << "  --grad-accum <K>         Gradient accumulation micro-steps per optimizer step\n"
        << "  --overfit-samples <K>    Restrict shard to first K samples for multi-epoch overfitting\n"
        << "  --shuffle                Enable deterministic epoch shuffling on shard dataset\n"
        << "  --grad-ckpt              Enable DiT gradient checkpointing (allows larger batches)\n"
        << "  --grad-ckpt-conv         Enable ConvNeXt gradient checkpointing (saves ~704 MiB*B at 1024px)\n"
        << "  --log-every <N>          Sync and print training log every N steps (default: 1)\n"
        << "  --precision <mode>       bf16 | fp8 | mxfp8\n"
        << "  --ema-cpu                Keep EMA shadow weights in host RAM (async pinned thread)\n"
        << "  --ema-every <K>          Update EMA every K optimizer steps with decay^K\n"
        << "  --save <path>            Save .udit checkpoint after run\n"
        << "  --save-every <N>         Periodically save .udit checkpoint every N steps (requires --save)\n"
        << "  --save-raw               Save live (non-EMA) weights instead of EMA shadow weights\n"
        << "  --load <path>            Load initial .udit checkpoint\n"
        << "  --check-budget           Print exact parameter & GMAC audit and exit\n"
        << "  --help                   Show this help\n";
}

void print_budget(const udit::BudgetReport& r) {
    std::printf("=== U-DiT-0.4B Parameter & Compute Budget ===\n");
    std::printf("  Input Stem + Out Head : %10zu (%6.2fM)\n", r.stem_and_out, r.stem_and_out / 1e6);
    std::printf("  Down/Up + Skip Fusion : %10zu (%6.2fM)\n", r.down_up_skip, r.down_up_skip / 1e6);
    std::printf("  ConvNeXt (Enc + Dec)  : %10zu (%6.2fM)\n", r.convnext_enc_dec,
                r.convnext_enc_dec / 1e6);
    std::printf("  Core Single-Stream DiT: %10zu (%6.2fM)\n", r.core_dit, r.core_dit / 1e6);
    std::printf("  Text Proj+Pool+Refiner: %10zu (%6.2fM)\n", r.text_branch, r.text_branch / 1e6);
    std::printf("  Conditioning (AdaLN)  : %10zu (%6.2fM)\n", r.conditioning, r.conditioning / 1e6);
    std::printf("  --------------------------------------------\n");
    std::printf("  Backbone Total        : %10zu (%6.2fM)\n", r.backbone_total,
                r.backbone_total / 1e6);
    std::printf("  Muon 2D / AdamW split : %6.2fM / %6.2fM\n", r.muon_params / 1e6,
                r.adamw_params / 1e6);
    std::printf("  Aux Train Heads       : %10zu (%6.2fM, discarded at inference)\n",
                r.aux_train_heads, r.aux_train_heads / 1e6);
    std::printf("  1024x1024 GMAC/step   : %.1f GMAC (L=128) | %.1f GMAC (L=256)\n",
                r.gmac_1024_l128, r.gmac_1024_l256);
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

}  // namespace

int main(int argc, char** argv) {
    std::string config_path;
    std::string shard_path;
    std::string save_path;
    std::string load_path;
    std::string prec_override;
    bool synthetic = false;
    bool check_budget = false;
    bool ema_cpu = false;
    bool force_grad_ckpt = false;
    bool force_grad_ckpt_conv = false;
    bool save_raw = false;
    bool enable_shuffle = false;
    int steps = 5;
    int batch_size = 1;
    int grad_accum_override = 0;
    int ema_every_override = 0;
    int overfit_samples = 0;
    int log_every = 1;
    int save_every = 0;

    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_help();
                return 0;
            } else if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
            } else if (arg == "--shard" && i + 1 < argc) {
                shard_path = argv[++i];
            } else if (arg == "--save" && i + 1 < argc) {
                save_path = argv[++i];
            } else if (arg == "--load" && i + 1 < argc) {
                load_path = argv[++i];
            } else if (arg == "--precision" && i + 1 < argc) {
                prec_override = argv[++i];
            } else if (arg == "--steps" && i + 1 < argc) {
                steps = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--batch" && i + 1 < argc) {
                batch_size = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--grad-accum" && i + 1 < argc) {
                grad_accum_override = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--ema-every" && i + 1 < argc) {
                ema_every_override = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--overfit-samples" && i + 1 < argc) {
                overfit_samples = std::stoi(argv[++i]);
            } else if (arg == "--log-every" && i + 1 < argc) {
                log_every = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--save-every" && i + 1 < argc) {
                save_every = std::max(0, std::stoi(argv[++i]));
            } else if (arg == "--grad-ckpt") {
                force_grad_ckpt = true;
            } else if (arg == "--grad-ckpt-conv") {
                force_grad_ckpt_conv = true;
            } else if (arg == "--shuffle") {
                enable_shuffle = true;
            } else if (arg == "--synthetic") {
                synthetic = true;
            } else if (arg == "--check-budget") {
                check_budget = true;
            } else if (arg == "--ema-cpu") {
                ema_cpu = true;
            } else if (arg == "--save-raw") {
                save_raw = true;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_help();
                return 2;
            }
        }

        udit::UDiTConfig cfg = config_path.empty() ? udit::UDiTConfig::canonical_0_4b()
                                                   : udit::UDiTConfig::from_json_file(config_path);
        if (prec_override == "bf16") cfg.precision = udit::PrecisionMode::BF16_BASE;
        else if (prec_override == "fp8") cfg.precision = udit::PrecisionMode::FP8_DYNAMIC;
        else if (prec_override == "mxfp8") cfg.precision = udit::PrecisionMode::MXFP8_SM120F;
        else if (!prec_override.empty()) {
            std::cerr << "Invalid --precision value: " << prec_override << "\n";
            return 2;
        }
        if (ema_cpu) cfg.ema_on_cpu = true;
        if (force_grad_ckpt) cfg.grad_checkpoint_dit = true;
        if (force_grad_ckpt_conv) cfg.grad_checkpoint_convnext = true;
        if (grad_accum_override > 0) cfg.grad_accum_steps = grad_accum_override;
        if (ema_every_override > 0) cfg.ema_update_every = ema_every_override;

        if (!check_budget && cfg.stage == udit::TrainStage::STAGE4_DMD2_1024) {
            std::cerr << "Error: Stage 4 (DMD2) requires multi-model orchestration (student + "
                         "frozen teacher + fake critic) and cannot run via single-model udit_train "
                         "CLI. Use UDiTTrainer::step_stage4_dmd2() directly.\n";
            return 2;
        }

        udit::CudaContext ctx(0);
        std::printf("GPU: %s (SM %d.%d, %.1f MiB VRAM)\n", ctx.props.name, ctx.props.major,
                    ctx.props.minor, ctx.props.totalGlobalMem / (1024.0 * 1024.0));

        // Keep --check-budget reporting aux heads, and skip unused aux heads when training without REPA/Stage3/4
        const bool need_aux = check_budget || (cfg.lambda_repa > 0.0f) ||
                              (cfg.stage == udit::TrainStage::STAGE3_HIGHRES_DISTILL_1024) ||
                              (cfg.stage == udit::TrainStage::STAGE4_DMD2_1024);
        udit::UDiTModel model(ctx, cfg, !check_budget, need_aux);
        auto rep = model.audit_parameter_budget();
        print_budget(rep);

        std::string zerr;
        if (!model.verify_zero_init_invariants(&zerr)) {
            std::cerr << "Zero-init invariant FAILED: " << zerr << "\n";
            return 1;
        }
        std::printf("Zero-init invariants: OK\n");
        if (check_budget) return 0;

        if (!load_path.empty()) {
            model.load_checkpoint(load_path);
            std::printf("Loaded checkpoint: %s\n", load_path.c_str());
        }

        const bool is_stage3 = (cfg.stage == udit::TrainStage::STAGE3_HIGHRES_DISTILL_1024);
        const int accum = std::max(1, cfg.grad_accum_steps);
        const float inv_accum = 1.0f / static_cast<float>(accum);
        const uint64_t shuffle_seed = enable_shuffle ? (cfg.seed ? cfg.seed : 42ULL) : 0ULL;
        const bool use_ema_save = cfg.enable_ema && !save_raw;

        udit::UDiTTrainer trainer(model);
        if (!shard_path.empty()) {
            udit::ShardDatasetReader reader(shard_path);
            udit::TrainingBatch batches[2];
            ScopedCudaEvent slot_compute_done[2];
            StreamSyncOnExit sync_guard{ctx};
            bool slot_used[2] = {false, false};

            const int total_micros = steps * accum;
            // Prefetch initial micro-batch into slot 0
            reader.prefetch_batch_async(ctx, 0, batch_size, batches[0], 0, overfit_samples,
                                        shuffle_seed);

            auto t_win0 = std::chrono::high_resolution_clock::now();
            int steps_in_win = 0;

            for (int s = 1; s <= steps; ++s) {
                const bool should_log = (s == 1 || s == steps || (s % log_every == 0));
                const bool should_periodic_save =
                    (save_every > 0 && !save_path.empty() && (s % save_every == 0) && s < steps);

                udit::TrainStepMetrics step_m{};
                for (int a = 0; a < accum; ++a) {
                    const int m_idx = (s - 1) * accum + a;
                    const int cur_slot = m_idx & 1;
                    const int next_slot = cur_slot ^ 1;

                    reader.wait_prefetch_on_compute(ctx, cur_slot);

                    if (m_idx + 1 < total_micros) {
                        if (slot_used[next_slot]) {
                            UDIT_CUDA_CHECK(cudaStreamWaitEvent(
                                ctx.copy_stream, slot_compute_done[next_slot].ev, 0));
                        }
                        reader.prefetch_batch_async(ctx, (m_idx + 1) * batch_size, batch_size,
                                                    batches[next_slot], next_slot, overfit_samples,
                                                    shuffle_seed);
                    }

                    const bool zero_before = (a == 0);
                    const bool apply_opt = (a == accum - 1);
                    const bool sync_now = apply_opt && (should_log || should_periodic_save);

                    udit::TrainStepMetrics m{};
                    if (is_stage3) {
                        m = trainer.step_stage3_distill(batches[cur_slot], s, -1.0f, zero_before,
                                                        apply_opt, inv_accum, sync_now);
                    } else {
                        m = trainer.step_stage1_2(batches[cur_slot], s, nullptr, nullptr,
                                                  zero_before, apply_opt, inv_accum, sync_now);
                    }

                    UDIT_CUDA_CHECK(cudaEventRecord(slot_compute_done[cur_slot].ev, ctx.stream));
                    slot_used[cur_slot] = true;

                    if (apply_opt) {
                        step_m = m;
                    }
                }
                ++steps_in_win;

                if (should_log) {
                    auto t_win1 = std::chrono::high_resolution_clock::now();
                    double avg_ms =
                        std::chrono::duration<double, std::milli>(t_win1 - t_win0).count() /
                        static_cast<double>(std::max(1, steps_in_win));
                    if (is_stage3) {
                        std::printf(
                            "step %d/%d | total=%.5f rf=%.5f tv=%.5f feat64=%.5f repa=%.5f | "
                            "gnorm=%.4f | %.1f ms/step\n",
                            s, steps, step_m.total_loss, step_m.rf_loss, step_m.teacher_v_loss,
                            step_m.feat_64_loss, step_m.repa_loss, step_m.grad_norm, avg_ms);
                    } else {
                        std::printf(
                            "step %d/%d | total=%.5f rf=%.5f repa=%.5f | gnorm=%.4f | %.1f ms/step\n",
                            s, steps, step_m.total_loss, step_m.rf_loss, step_m.repa_loss,
                            step_m.grad_norm, avg_ms);
                    }
                    std::fflush(stdout);
                    t_win0 = std::chrono::high_resolution_clock::now();
                    steps_in_win = 0;
                }

                if (should_periodic_save) {
                    model.save_checkpoint(save_path, use_ema_save, false);
                    std::printf("Saved periodic %s checkpoint at step %d: %s\n",
                                use_ema_save ? "EMA" : "raw", s, save_path.c_str());
                    std::fflush(stdout);
                    t_win0 = std::chrono::high_resolution_clock::now();
                }
            }
            ctx.sync();
        } else if (synthetic) {
            udit::TrainingBatch batch;
            batch.B = batch_size;
            batch.L = std::min(128, cfg.max_text_len);
            batch.H = cfg.target_height;
            batch.W = cfg.target_width;
            size_t lat_n = static_cast<size_t>(batch.B) * cfg.latent_channels * (batch.H / 8) *
                           (batch.W / 8);
            size_t txt_n = static_cast<size_t>(batch.B) * batch.L * cfg.d_txt;
            std::vector<udit::bf16> h_lat(lat_n, udit::f32_to_bf16(0.25f));
            std::vector<udit::bf16> h_txt(txt_n, udit::f32_to_bf16(0.1f));
            std::vector<uint8_t> h_mask(static_cast<size_t>(batch.B) * batch.L, 1);
            batch.x0_latent.copy_from_host(h_lat.data(), lat_n, ctx.stream);
            batch.txt_hidden.copy_from_host(h_txt.data(), txt_n, ctx.stream);
            batch.text_mask.copy_from_host(h_mask.data(), h_mask.size(), ctx.stream);
            if (is_stage3) {
                size_t tf_n = static_cast<size_t>(batch.B) * (batch.H / 16) * (batch.W / 16) *
                              cfg.d_teacher;
                std::vector<udit::bf16> h_tv(lat_n, udit::f32_to_bf16(0.15f));
                std::vector<udit::bf16> h_tf(tf_n, udit::f32_to_bf16(0.05f));
                batch.teacher_v.copy_from_host(h_tv.data(), lat_n, ctx.stream);
                batch.teacher_feat0.copy_from_host(h_tf.data(), tf_n, ctx.stream);
                batch.teacher_feat1.copy_from_host(h_tf.data(), tf_n, ctx.stream);
            }
            ctx.sync();

            auto t_win0 = std::chrono::high_resolution_clock::now();
            int steps_in_win = 0;
            for (int s = 1; s <= steps; ++s) {
                const bool should_log = (s == 1 || s == steps || (s % log_every == 0));
                udit::TrainStepMetrics step_m{};
                for (int a = 0; a < accum; ++a) {
                    const bool zero_before = (a == 0);
                    const bool apply_opt = (a == accum - 1);
                    const bool sync_now = apply_opt && should_log;
                    udit::TrainStepMetrics m{};
                    if (is_stage3) {
                        m = trainer.step_stage3_distill(batch, s, -1.0f, zero_before, apply_opt,
                                                        inv_accum, sync_now);
                    } else {
                        m = trainer.step_stage1_2(batch, s, nullptr, nullptr, zero_before,
                                                  apply_opt, inv_accum, sync_now);
                    }
                    if (apply_opt) step_m = m;
                }
                ++steps_in_win;
                if (should_log) {
                    auto t_win1 = std::chrono::high_resolution_clock::now();
                    double avg_ms =
                        std::chrono::duration<double, std::milli>(t_win1 - t_win0).count() /
                        static_cast<double>(std::max(1, steps_in_win));
                    if (is_stage3) {
                        std::printf(
                            "synthetic step %d/%d (%dx%d, L=%d, accum=%d) | rf=%.5f tv=%.5f "
                            "feat64=%.5f | gnorm=%.4f | %.1f ms/step\n",
                            s, steps, batch.H, batch.W, batch.L, accum, step_m.rf_loss,
                            step_m.teacher_v_loss, step_m.feat_64_loss, step_m.grad_norm, avg_ms);
                    } else {
                        std::printf(
                            "synthetic step %d/%d (%dx%d, L=%d, accum=%d) | rf=%.5f | gnorm=%.4f | "
                            "%.1f ms/step\n",
                            s, steps, batch.H, batch.W, batch.L, accum, step_m.rf_loss,
                            step_m.grad_norm, avg_ms);
                    }
                    std::fflush(stdout);
                    t_win0 = std::chrono::high_resolution_clock::now();
                    steps_in_win = 0;
                }
            }
            ctx.sync();
        } else {
            std::cerr << "Specify either --shard <path>, --synthetic, or --check-budget.\n";
            return 2;
        }

        if (!save_path.empty()) {
            model.save_checkpoint(save_path, use_ema_save, false);
            std::printf("Saved %s checkpoint: %s\n", use_ema_save ? "EMA" : "raw",
                        save_path.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
