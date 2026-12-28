#pragma once

/**
 * @file udit_config.h
 * @brief Complete configuration for U-DiT-0.4B architecture, precision modes,
 *        3D-mRoPE scaling, Looped-DiT v1.1, training stages 1-4, and JSON I/O.
 */

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace udit {

/** @brief Matrix multiplication precision mode (activations/residuals remain BF16 base). */
enum class PrecisionMode : int {
    BF16_BASE = 0,     ///< Pure BF16 Tensor Cores (FP32 accumulation)
    FP8_DYNAMIC = 1,   ///< Dynamic per-tensor FP8 (E4M3 fwd, E5M2 grad) via cuBLASLt
    MXFP8_SM120F = 2,  ///< Blackwell sm_120f block-scaled MXFP8 (VEC32_UE8M0 128x4 swizzle)
};

/** @brief Spatial frequency scaling mode for 3D-mRoPE resolution transfer (512px -> 1024px). */
enum class RopeScalingMode : int {
    NONE = 0,
    NTK = 1,
    YARN = 2,
};

/** @brief Training stage identifier matching RFC Section 4.3 & Section 5. */
enum class TrainStage : int {
    STAGE1_WARMUP_256 = 1,
    STAGE2_PRETRAIN_512 = 2,
    STAGE3_HIGHRES_DISTILL_1024 = 3,
    STAGE4_DMD2_1024 = 4,
};

/**
 * @brief Architectural and training configuration for U-DiT-0.4B (Single-Stream).
 */
struct UDiTConfig {
    // Latent & text contracts (Section 1)
    int latent_channels = 32;      ///< FLUX.2 VAE f=8, C=32
    int d_txt = 1024;              ///< Qwen3.5-0.8B hidden_states[-2] dim
    int max_text_len = 256;        ///< L_txt <= 256

    // Backbone dimensions (Section 2 & 3 -> 390.2M total)
    int c_conv = 512;              ///< ConvNeXt channel width (stride 16, 64x64 at 1024px)
    int conv_expansion = 4;        ///< ConvNeXt MLP expansion (512 -> 2048 -> 512)
    int n_enc_conv = 8;            ///< Encoder ConvNeXt blocks
    int n_dec_conv = 8;            ///< Decoder ConvNeXt blocks
    int d_model = 1024;            ///< Core DiT & Text Refiner hidden dim
    int n_heads = 16;              ///< Attention heads (d_head = 64)
    int d_head = 64;               ///< Head dimension (3D-mRoPE split 16, 24, 24)
    int d_ffn = 2560;              ///< SwiGLU intermediate dim
    int n_dit_blocks = 26;         ///< Core Single-Stream DiT depth (0..25)
    int n_text_refiner = 2;        ///< Text Refiner depth
    int time_sin_dim = 256;        ///< Sinusoidal timestep embedding dim

    // Auxiliary training-only head dimensions (discarded at inference)
    int d_dino = 768;              ///< DINOv3 patch-16 feature dim (768 ViT-B/16, 1024 ViT-L/16)
    int repa_tap_block = 9;        ///< 0-indexed DiT block for REPA (10th of 26, ~38%)
    int d_teacher = 3072;          ///< FLUX.2-klein-4B DiT hidden dim (24 * 128)
    int distill_dec_tap0 = 3;      ///< 0-indexed Decoder ConvNeXt tap 0
    int distill_dec_tap1 = 7;      ///< 0-indexed Decoder ConvNeXt tap 1

    // Topology & R&D v1.1 switches
    bool uskip_visual_only = true;  ///< Recommended: apply U-skips only to [:, L:, :]
    bool looped_dit_v11 = false;    ///< R&D v1.1: loop middle blocks 9..16 x2 (34 effective)
    int loop_start_block = 9;       ///< First block inside Looped-DiT loop
    int loop_end_block = 16;        ///< Last block inside Looped-DiT loop (inclusive)

    // 3D-mRoPE settings
    int rope_base_grid = 16;  ///< Reference 512px stride-32 grid (16x16)
    float rope_theta = 10000.0f;
    RopeScalingMode rope_scaling = RopeScalingMode::NTK;

    // Precision & memory controls
    PrecisionMode precision = PrecisionMode::FP8_DYNAMIC;
    bool grad_checkpoint_dit = true;       ///< Recompute DiT block internals during backward
    bool grad_checkpoint_convnext = false; ///< Recompute ConvNeXt block internals (saves ~768 MiB*B at 1024px)
    bool enable_ema = true;                ///< Maintain EMA shadow weights
    bool ema_on_cpu = false;               ///< Optional host-pinned EMA offload for 8GB GPUs
    int ema_update_every = 1;              ///< Update EMA every K optimizer steps with decay^K
    int grad_accum_steps = 1;              ///< Gradient accumulation micro-steps per optimizer step

    // Training stage & hyperparameters (Section 4)
    TrainStage stage = TrainStage::STAGE1_WARMUP_256;
    int target_height = 256;
    int target_width = 256;
    float shift_alpha = 1.0f;         ///< 1.0 (256px), 2.0 (512px), 3.0 (1024px)
    float cfg_dropout = 0.10f;        ///< 10% empty-text dropout
    float lambda_repa = 0.5f;         ///< REPA weight (decays toward 0 in Stage 3)
    float lambda_rf = 1.0f;           ///< Rectified Flow MSE weight
    float lambda_teacher_v = 1.0f;    ///< Stage 3 velocity distillation weight
    float lambda_feat_64 = 0.5f;      ///< Stage 3 64x64 feature distillation weight
    float lambda_gan = 0.05f;         ///< Stage 4 DMD2 GAN branch weight
    int dmd2_nfe_steps = 4;           ///< 4-NFE CFG-free target inference
    int dmd2_ttur_critic_steps = 5;   ///< Critic updates per generator update
    float teacher_cfg_scale = 4.0f;   ///< Teacher CFG scale during distillation
    int stage1_max_warmup_steps = 15000;  ///< Invariant #1 guard rail
    bool teacher_license_confirmed = false;  ///< Invariant #5 pre-flight flag

    // Optimizer (Hybrid Muon + AdamW + EMA)
    float muon_lr = 1e-3f;
    float muon_momentum = 0.95f;
    int muon_ns_steps = 5;
    float adamw_lr = 1e-4f;
    float adamw_beta1 = 0.9f;
    float adamw_beta2 = 0.95f;
    float weight_decay = 0.01f;
    float grad_clip_norm = 1.0f;
    float ema_decay_min = 0.999f;
    float ema_decay_max = 0.9999f;
    uint64_t seed = 42ULL;

    /** @brief Canonical 390.2M U-DiT-0.4B backbone configuration. */
    static UDiTConfig canonical_0_4b() { return UDiTConfig{}; }

    /** @brief Scaled micro configuration preserving full topology for fast unit/gradient tests. */
    static UDiTConfig micro_test(bool looped = false) {
        UDiTConfig cfg;
        cfg.latent_channels = 32;
        cfg.d_txt = 128;
        cfg.max_text_len = 32;
        cfg.c_conv = 64;
        cfg.conv_expansion = 4;
        cfg.n_enc_conv = 2;
        cfg.n_dec_conv = 2;
        cfg.d_model = 128;
        cfg.n_heads = 2;
        cfg.d_head = 64;
        cfg.d_ffn = 256;
        cfg.n_dit_blocks = 6;
        cfg.n_text_refiner = 1;
        cfg.time_sin_dim = 64;
        cfg.d_dino = 64;
        cfg.repa_tap_block = 2;
        cfg.d_teacher = 128;
        cfg.distill_dec_tap0 = 0;
        cfg.distill_dec_tap1 = 1;
        cfg.looped_dit_v11 = looped;
        cfg.loop_start_block = 2;
        cfg.loop_end_block = 3;
        cfg.target_height = 64;
        cfg.target_width = 64;
        cfg.grad_checkpoint_dit = false;
        cfg.precision = PrecisionMode::BF16_BASE;
        return cfg;
    }

    /** @brief Validate divisibility and structural invariants before allocation. */
    void validate() const {
        if (latent_channels <= 0 || d_txt <= 0 || max_text_len <= 0 || c_conv <= 0 ||
            conv_expansion <= 0 || d_model <= 0 || n_heads <= 0 || d_ffn <= 0) {
            throw std::invalid_argument("Core model dimensions must be strictly positive");
        }
        if (n_enc_conv < 0 || n_dec_conv < 0 || n_text_refiner < 0) {
            throw std::invalid_argument("Layer counts (n_enc_conv, n_dec_conv, n_text_refiner) must be >= 0");
        }
        if (time_sin_dim <= 0 || (time_sin_dim % 2) != 0 || time_sin_dim > 2048) {
            throw std::invalid_argument("time_sin_dim must be an even integer in [2, 2048]");
        }
        if (d_model != n_heads * d_head) {
            throw std::invalid_argument("d_model must equal n_heads * d_head");
        }
        if (d_head != 64) {
            throw std::invalid_argument("3D-mRoPE (16,24,24) and FlashAttention require d_head == 64");
        }
        if (n_dit_blocks < 2 || (n_dit_blocks % 2) != 0) {
            throw std::invalid_argument("n_dit_blocks must be an even integer >= 2 for U-Skip pairing");
        }
        if (repa_tap_block < 0 || repa_tap_block >= n_dit_blocks) {
            throw std::invalid_argument("repa_tap_block must be in [0, n_dit_blocks)");
        }
        if (n_dec_conv > 0 &&
            (distill_dec_tap0 < 0 || distill_dec_tap0 >= n_dec_conv || distill_dec_tap1 < 0 ||
             distill_dec_tap1 >= n_dec_conv)) {
            throw std::invalid_argument("distill_dec_tap0/1 must be in [0, n_dec_conv)");
        }
        if (d_dino <= 0 || d_teacher <= 0) {
            throw std::invalid_argument("d_dino and d_teacher must be strictly positive");
        }
        if (rope_base_grid <= 0 || rope_theta <= 0.0f) {
            throw std::invalid_argument("rope_base_grid and rope_theta must be strictly positive");
        }
        if (ema_update_every < 1 || grad_accum_steps < 1) {
            throw std::invalid_argument("ema_update_every and grad_accum_steps must be >= 1");
        }
        if (target_height <= 0 || target_width <= 0 || target_height % 32 != 0 ||
            target_width % 32 != 0) {
            throw std::invalid_argument(
                "target_height and target_width must be positive multiples of 32px");
        }
        if (looped_dit_v11) {
            int half = n_dit_blocks / 2;
            if (loop_start_block < 0 || loop_end_block >= n_dit_blocks ||
                loop_start_block >= half || loop_end_block < half) {
                throw std::invalid_argument("Looped-DiT range must straddle the core midpoint");
            }
        }
    }

    /** @brief Serialize key config fields to compact JSON string. */
    std::string to_json() const {
        std::ostringstream os;
        os << "{\n"
           << "  \"latent_channels\": " << latent_channels << ",\n"
           << "  \"d_txt\": " << d_txt << ",\n"
           << "  \"max_text_len\": " << max_text_len << ",\n"
           << "  \"c_conv\": " << c_conv << ",\n"
           << "  \"conv_expansion\": " << conv_expansion << ",\n"
           << "  \"n_enc_conv\": " << n_enc_conv << ",\n"
           << "  \"n_dec_conv\": " << n_dec_conv << ",\n"
           << "  \"d_model\": " << d_model << ",\n"
           << "  \"n_heads\": " << n_heads << ",\n"
           << "  \"d_head\": " << d_head << ",\n"
           << "  \"d_ffn\": " << d_ffn << ",\n"
           << "  \"n_dit_blocks\": " << n_dit_blocks << ",\n"
           << "  \"n_text_refiner\": " << n_text_refiner << ",\n"
           << "  \"time_sin_dim\": " << time_sin_dim << ",\n"
           << "  \"d_dino\": " << d_dino << ",\n"
           << "  \"repa_tap_block\": " << repa_tap_block << ",\n"
           << "  \"d_teacher\": " << d_teacher << ",\n"
           << "  \"distill_dec_tap0\": " << distill_dec_tap0 << ",\n"
           << "  \"distill_dec_tap1\": " << distill_dec_tap1 << ",\n"
           << "  \"uskip_visual_only\": " << (uskip_visual_only ? "true" : "false") << ",\n"
           << "  \"looped_dit_v11\": " << (looped_dit_v11 ? "true" : "false") << ",\n"
           << "  \"loop_start_block\": " << loop_start_block << ",\n"
           << "  \"loop_end_block\": " << loop_end_block << ",\n"
           << "  \"rope_base_grid\": " << rope_base_grid << ",\n"
           << "  \"rope_scaling\": " << static_cast<int>(rope_scaling) << ",\n"
           << "  \"precision\": " << static_cast<int>(precision) << ",\n"
           << "  \"grad_checkpoint_dit\": " << (grad_checkpoint_dit ? "true" : "false") << ",\n"
           << "  \"grad_checkpoint_convnext\": " << (grad_checkpoint_convnext ? "true" : "false")
           << ",\n"
           << "  \"grad_accum_steps\": " << grad_accum_steps << ",\n"
           << "  \"ema_update_every\": " << ema_update_every << ",\n"
           << "  \"stage\": " << static_cast<int>(stage) << ",\n"
           << "  \"target_height\": " << target_height << ",\n"
           << "  \"target_width\": " << target_width << ",\n"
           << "  \"shift_alpha\": " << shift_alpha << ",\n"
           << "  \"lambda_repa\": " << lambda_repa << ",\n"
           << "  \"lambda_teacher_v\": " << lambda_teacher_v << ",\n"
           << "  \"lambda_feat_64\": " << lambda_feat_64 << ",\n"
           << "  \"dmd2_nfe_steps\": " << dmd2_nfe_steps << ",\n"
           << "  \"teacher_license_confirmed\": "
           << (teacher_license_confirmed ? "true" : "false") << ",\n"
           << "  \"muon_lr\": " << muon_lr << ",\n"
           << "  \"adamw_lr\": " << adamw_lr << "\n"
           << "}\n";
        return os.str();
    }

    /** @brief Parse flat JSON config file (overrides defaults for present keys). */
    static UDiTConfig from_json_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            throw std::runtime_error("Cannot open config JSON file: " + path);
        }
        std::stringstream ss;
        ss << f.rdbuf();
        return from_json_string(ss.str());
    }

    static void validate_json_object_syntax(const std::string& s) {
        size_t i = 0;
        const size_t n = s.size();
        auto skip_ws = [&]() {
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
        };
        auto parse_string = [&]() {
            if (i >= n || s[i] != '"') {
                throw std::runtime_error("Malformed JSON config: expected string");
            }
            ++i;
            while (i < n) {
                char c = s[i++];
                if (c == '\\') {
                    if (i >= n) throw std::runtime_error("Malformed JSON config: dangling escape");
                    ++i;
                } else if (c == '"') {
                    return;
                } else if (static_cast<unsigned char>(c) < 0x20) {
                    throw std::runtime_error("Malformed JSON config: control char in string");
                }
            }
            throw std::runtime_error("Malformed JSON config: unterminated string");
        };
        auto parse_number = [&]() {
            if (i < n && s[i] == '-') ++i;
            if (i >= n || s[i] < '0' || s[i] > '9') {
                throw std::runtime_error("Malformed JSON config: invalid number");
            }
            if (s[i] == '0') {
                ++i;
            } else {
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < n && s[i] == '.') {
                ++i;
                if (i >= n || s[i] < '0' || s[i] > '9') {
                    throw std::runtime_error("Malformed JSON config: invalid fraction");
                }
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < n && (s[i] == 'e' || s[i] == 'E')) {
                ++i;
                if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
                if (i >= n || s[i] < '0' || s[i] > '9') {
                    throw std::runtime_error("Malformed JSON config: invalid exponent");
                }
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            }
        };
        auto parse_value = [&](auto&& self, int depth) -> void {
            if (depth > 32) throw std::runtime_error("Malformed JSON config: nesting too deep");
            skip_ws();
            if (i >= n) throw std::runtime_error("Malformed JSON config: unexpected EOF");
            char c = s[i];
            if (c == '"') {
                parse_string();
            } else if (c == '{') {
                ++i;
                skip_ws();
                if (i < n && s[i] == '}') {
                    ++i;
                    return;
                }
                while (true) {
                    skip_ws();
                    parse_string();
                    skip_ws();
                    if (i >= n || s[i] != ':') {
                        throw std::runtime_error("Malformed JSON config: expected ':'");
                    }
                    ++i;
                    self(self, depth + 1);
                    skip_ws();
                    if (i < n && s[i] == ',') {
                        ++i;
                        continue;
                    }
                    if (i < n && s[i] == '}') {
                        ++i;
                        return;
                    }
                    throw std::runtime_error("Malformed JSON config: expected ',' or '}'");
                }
            } else if (c == '[') {
                ++i;
                skip_ws();
                if (i < n && s[i] == ']') {
                    ++i;
                    return;
                }
                while (true) {
                    self(self, depth + 1);
                    skip_ws();
                    if (i < n && s[i] == ',') {
                        ++i;
                        continue;
                    }
                    if (i < n && s[i] == ']') {
                        ++i;
                        return;
                    }
                    throw std::runtime_error("Malformed JSON config: expected ',' or ']'");
                }
            } else if (c == 't' && s.compare(i, 4, "true") == 0) {
                i += 4;
            } else if (c == 'f' && s.compare(i, 5, "false") == 0) {
                i += 5;
            } else if (c == 'n' && s.compare(i, 4, "null") == 0) {
                i += 4;
            } else if (c == '-' || (c >= '0' && c <= '9')) {
                parse_number();
            } else {
                throw std::runtime_error("Malformed JSON config: unexpected token");
            }
        };

        skip_ws();
        if (i >= n || s[i] != '{') {
            throw std::runtime_error("Malformed JSON config: root must be a JSON object");
        }
        parse_value(parse_value, 0);
        skip_ws();
        if (i != n) {
            throw std::runtime_error("Malformed JSON config: trailing characters after object");
        }
    }

    static UDiTConfig from_json_string(const std::string& text) {
        validate_json_object_syntax(text);
        UDiTConfig cfg;
        auto find_val = [&](const std::string& key) -> std::string {
            std::string pattern = "\"" + key + "\"";
            size_t pos = text.find(pattern);
            if (pos == std::string::npos) return "";
            pos = text.find(':', pos + pattern.size());
            if (pos == std::string::npos) return "";
            ++pos;
            while (pos < text.size() &&
                   (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
                ++pos;
            }
            if (pos >= text.size()) return "";
            if (text[pos] == '"') {
                size_t end = text.find('"', pos + 1);
                return (end == std::string::npos) ? "" : text.substr(pos + 1, end - pos - 1);
            }
            size_t end = pos;
            while (end < text.size() && text[end] != ',' && text[end] != '}' &&
                   text[end] != '\n' && text[end] != '\r' && text[end] != ' ') {
                ++end;
            }
            return text.substr(pos, end - pos);
        };

        auto load_int = [&](const std::string& k, int& dst) {
            auto v = find_val(k);
            if (!v.empty()) dst = std::stoi(v);
        };
        auto load_float = [&](const std::string& k, float& dst) {
            auto v = find_val(k);
            if (!v.empty()) dst = std::stof(v);
        };
        auto load_bool = [&](const std::string& k, bool& dst) {
            auto v = find_val(k);
            if (v == "true" || v == "1") dst = true;
            else if (v == "false" || v == "0") dst = false;
        };

        load_int("latent_channels", cfg.latent_channels);
        load_int("d_txt", cfg.d_txt);
        load_int("max_text_len", cfg.max_text_len);
        load_int("c_conv", cfg.c_conv);
        load_int("conv_expansion", cfg.conv_expansion);
        load_int("n_enc_conv", cfg.n_enc_conv);
        load_int("n_dec_conv", cfg.n_dec_conv);
        load_int("d_model", cfg.d_model);
        load_int("n_heads", cfg.n_heads);
        load_int("d_head", cfg.d_head);
        load_int("d_ffn", cfg.d_ffn);
        load_int("n_dit_blocks", cfg.n_dit_blocks);
        load_int("n_text_refiner", cfg.n_text_refiner);
        load_int("time_sin_dim", cfg.time_sin_dim);
        load_int("d_dino", cfg.d_dino);
        load_int("repa_tap_block", cfg.repa_tap_block);
        load_int("d_teacher", cfg.d_teacher);
        load_int("distill_dec_tap0", cfg.distill_dec_tap0);
        load_int("distill_dec_tap1", cfg.distill_dec_tap1);
        if (cfg.repa_tap_block >= cfg.n_dit_blocks) {
            cfg.repa_tap_block = std::max(0, (cfg.n_dit_blocks * 38) / 100);
        }
        if (cfg.distill_dec_tap0 >= cfg.n_dec_conv) {
            cfg.distill_dec_tap0 = std::max(0, cfg.n_dec_conv / 2 - 1);
        }
        if (cfg.distill_dec_tap1 >= cfg.n_dec_conv) {
            cfg.distill_dec_tap1 = std::max(0, cfg.n_dec_conv - 1);
        }
        load_bool("uskip_visual_only", cfg.uskip_visual_only);
        load_bool("looped_dit_v11", cfg.looped_dit_v11);
        load_int("loop_start_block", cfg.loop_start_block);
        load_int("loop_end_block", cfg.loop_end_block);
        load_int("rope_base_grid", cfg.rope_base_grid);
        load_float("rope_theta", cfg.rope_theta);
        load_bool("grad_checkpoint_dit", cfg.grad_checkpoint_dit);
        load_bool("grad_checkpoint_convnext", cfg.grad_checkpoint_convnext);
        load_bool("enable_ema", cfg.enable_ema);
        load_bool("ema_on_cpu", cfg.ema_on_cpu);
        load_int("ema_update_every", cfg.ema_update_every);
        load_int("grad_accum_steps", cfg.grad_accum_steps);
        if (cfg.ema_update_every < 1) cfg.ema_update_every = 1;
        if (cfg.grad_accum_steps < 1) cfg.grad_accum_steps = 1;
        // Parse legacy square "resolution" first so explicit target_height/target_width always win
        auto res_v = find_val("resolution");
        if (!res_v.empty()) {
            int res = std::stoi(res_v);
            cfg.target_height = res;
            cfg.target_width = res;
        }
        load_int("target_height", cfg.target_height);
        load_int("target_width", cfg.target_width);
        load_float("shift_alpha", cfg.shift_alpha);
        load_float("cfg_dropout", cfg.cfg_dropout);
        load_float("lambda_repa", cfg.lambda_repa);
        load_float("lambda_rf", cfg.lambda_rf);
        load_float("lambda_teacher_v", cfg.lambda_teacher_v);
        load_float("lambda_feat_64", cfg.lambda_feat_64);
        load_float("lambda_gan", cfg.lambda_gan);
        load_int("dmd2_nfe_steps", cfg.dmd2_nfe_steps);
        load_int("nfe_steps", cfg.dmd2_nfe_steps);
        load_int("dmd2_ttur_critic_steps", cfg.dmd2_ttur_critic_steps);
        load_int("ttur_critic_steps", cfg.dmd2_ttur_critic_steps);
        load_float("teacher_cfg_scale", cfg.teacher_cfg_scale);
        load_int("stage1_max_warmup_steps", cfg.stage1_max_warmup_steps);
        load_int("max_warmup_steps", cfg.stage1_max_warmup_steps);
        load_bool("teacher_license_confirmed", cfg.teacher_license_confirmed);
        load_float("muon_lr", cfg.muon_lr);
        load_float("muon_momentum", cfg.muon_momentum);
        load_int("muon_ns_steps", cfg.muon_ns_steps);
        load_float("adamw_lr", cfg.adamw_lr);
        load_float("adamw_beta1", cfg.adamw_beta1);
        load_float("adamw_beta2", cfg.adamw_beta2);
        load_float("weight_decay", cfg.weight_decay);
        load_float("grad_clip_norm", cfg.grad_clip_norm);
        load_float("ema_decay_min", cfg.ema_decay_min);
        load_float("ema_decay_max", cfg.ema_decay_max);
        auto seed_v = find_val("seed");
        if (!seed_v.empty()) cfg.seed = std::stoull(seed_v);

        auto st = find_val("stage");
        if (!st.empty()) cfg.stage = static_cast<TrainStage>(std::stoi(st));

        auto prec = find_val("precision");
        if (prec == "bf16" || prec == "0") cfg.precision = PrecisionMode::BF16_BASE;
        else if (prec == "fp8" || prec == "1") cfg.precision = PrecisionMode::FP8_DYNAMIC;
        else if (prec == "mxfp8" || prec == "2") cfg.precision = PrecisionMode::MXFP8_SM120F;

        auto rope = find_val("rope_scaling");
        if (rope == "none" || rope == "0") cfg.rope_scaling = RopeScalingMode::NONE;
        else if (rope == "ntk" || rope == "1") cfg.rope_scaling = RopeScalingMode::NTK;
        else if (rope == "yarn" || rope == "2") cfg.rope_scaling = RopeScalingMode::YARN;

        cfg.validate();
        return cfg;
    }
};

}  // namespace udit
