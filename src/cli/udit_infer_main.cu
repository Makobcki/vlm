/**
 * @file udit_infer_main.cu
 * @brief Native CUDA 13.4 CLI sampler for 4-NFE CFG-free DMD2 & N-step CFG inference + profiler.
 */

#include "udit_ops_train.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_help() {
    std::cout
        << "Usage: udit_infer [options]\n"
        << "Options:\n"
        << "  --config <path>          JSON config (optional, defaults to canonical 0.4B)\n"
        << "  --checkpoint <path>      Optional .udit backbone checkpoint\n"
        << "  --height <H>             Image height (multiple of 32, default: 1024)\n"
        << "  --width <W>              Image width (multiple of 32, default: 1024)\n"
        << "  --text-len <L>           Prompt token length <= 256 (default: 128)\n"
        << "  --nfe <N>                Euler NFE steps (default: 4 for DMD2)\n"
        << "  --shift-alpha <A>        Flow shift alpha (default: 3.0 at 1024px)\n"
        << "  --precision <mode>       bf16 | fp8 | mxfp8 (default: fp8)\n"
        << "  --looped                 Enable Looped-DiT v1.1 (34 effective DiT blocks)\n"
        << "  --help                   Show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path;
    std::string ckpt_path;
    std::string prec_override;
    int H = 1024, W = 1024, L = 128, nfe = 4;
    bool height_set = false, width_set = false;
    float shift_alpha = 3.0f;
    bool looped_override = false;

    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_help();
                return 0;
            } else if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
            } else if (arg == "--checkpoint" && i + 1 < argc) {
                ckpt_path = argv[++i];
            } else if (arg == "--height" && i + 1 < argc) {
                H = std::stoi(argv[++i]);
                height_set = true;
            } else if (arg == "--width" && i + 1 < argc) {
                W = std::stoi(argv[++i]);
                width_set = true;
            } else if (arg == "--text-len" && i + 1 < argc) {
                L = std::stoi(argv[++i]);
            } else if (arg == "--nfe" && i + 1 < argc) {
                nfe = std::stoi(argv[++i]);
            } else if (arg == "--shift-alpha" && i + 1 < argc) {
                shift_alpha = std::stof(argv[++i]);
            } else if (arg == "--precision" && i + 1 < argc) {
                prec_override = argv[++i];
            } else if (arg == "--looped") {
                looped_override = true;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_help();
                return 2;
            }
        }

        udit::UDiTConfig cfg = config_path.empty() ? udit::UDiTConfig::canonical_0_4b()
                                                   : udit::UDiTConfig::from_json_file(config_path);
        if (looped_override) cfg.looped_dit_v11 = true;
        if (!prec_override.empty()) {
            if (prec_override == "bf16") cfg.precision = udit::PrecisionMode::BF16_BASE;
            else if (prec_override == "fp8") cfg.precision = udit::PrecisionMode::FP8_DYNAMIC;
            else if (prec_override == "mxfp8") cfg.precision = udit::PrecisionMode::MXFP8_SM120F;
            else {
                std::cerr << "Invalid --precision value: " << prec_override << "\n";
                return 2;
            }
        }
        if (!height_set && !config_path.empty()) H = cfg.target_height;
        if (!width_set && !config_path.empty()) W = cfg.target_width;
        if (H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0) {
            std::cerr << "Invalid --height/--width: must be positive multiples of 32\n";
            return 2;
        }
        if (L <= 0 || L > cfg.max_text_len) {
            std::cerr << "Invalid --text-len: must be in [1, " << cfg.max_text_len << "]\n";
            return 2;
        }
        if (nfe <= 0) {
            std::cerr << "Invalid --nfe: must be >= 1\n";
            return 2;
        }
        if (!(shift_alpha > 0.0f && std::isfinite(shift_alpha))) {
            std::cerr << "Invalid --shift-alpha: must be finite and > 0\n";
            return 2;
        }

        const char* prec_label = (cfg.precision == udit::PrecisionMode::BF16_BASE)
                                     ? "bf16"
                                     : ((cfg.precision == udit::PrecisionMode::MXFP8_SM120F)
                                            ? "mxfp8"
                                            : "fp8");

        udit::CudaContext ctx(0);
        udit::UDiTModel model(ctx, cfg, false, false);
        if (!ckpt_path.empty()) model.load_checkpoint(ckpt_path);

        auto rep = model.audit_parameter_budget();
        udit::UDiTTrainer trainer(model);

        std::vector<udit::bf16> h_txt(static_cast<size_t>(L) * cfg.d_txt, udit::f32_to_bf16(0.1f));
        std::vector<uint8_t> h_mask(L, 1);
        udit::DeviceBuffer<udit::bf16> d_txt, d_lat;
        udit::DeviceBuffer<uint8_t> d_mask;
        d_txt.copy_from_host(h_txt.data(), h_txt.size(), ctx.stream);
        d_mask.copy_from_host(h_mask.data(), h_mask.size(), ctx.stream);
        ctx.sync();

        // Warmup 1 step
        trainer.sample_euler_rf(d_txt.data(), d_mask.data(), nullptr, nullptr, 1, L, H, W, 1,
                                shift_alpha, 1.0f, d_lat);

        auto t0 = std::chrono::high_resolution_clock::now();
        trainer.sample_euler_rf(d_txt.data(), d_mask.data(), nullptr, nullptr, 1, L, H, W, nfe,
                                shift_alpha, 1.0f, d_lat);
        auto t1 = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double D = cfg.d_model;
        double C = cfg.c_conv;
        double C_mid = C * cfg.conv_expansion;
        double C_patch = 4.0 * cfg.latent_channels;
        double FFN = cfg.d_ffn;
        double N_16 = static_cast<double>(H / 16) * static_cast<double>(W / 16);
        double N_32 = static_cast<double>(H / 32) * static_cast<double>(W / 32);
        double N_tot = static_cast<double>(L) + N_32;
        double eff_dit = static_cast<double>(model.last_effective_dit_passes());
        double mac = 0.0;
        mac += 2.0 * (C_patch * C * 9.0) * N_16;
        mac += (C * D * 4.0) * N_32 + (D * 4.0 * C) * N_32 + (2.0 * C * C) * N_16;
        mac += (cfg.n_enc_conv + cfg.n_dec_conv) * (C * 49.0 + 2.0 * C * C_mid) * N_16;
        mac += eff_dit * ((4.0 * D * D + 3.0 * D * FFN) * N_tot + 2.0 * N_tot * N_tot * D);
        mac += (cfg.d_txt * D + D * cfg.n_heads) * L + D * D;
        mac += cfg.n_text_refiner * ((4.0 * D * D + 3.0 * D * FFN) * L + 2.0 * L * L * D);
        double gmac_step = mac * 1e-9;
        std::printf("U-DiT-0.4B Inference (%s, sm_%d%d, %s)\n", ctx.props.name, ctx.props.major,
                    ctx.props.minor, prec_label);
        std::printf("  Backbone params : %.2fM (effective DiT blocks: %d)\n",
                    rep.backbone_total / 1e6, model.last_effective_dit_passes());
        std::printf("  Resolution / L  : %dx%d (latent [1, 32, %d, %d]), L=%d\n", H, W, H / 8,
                    W / 8, L);
        std::printf("  NFE=%d latency  : %.2f ms total (%.2f ms/NFE) | ~%.2f TMAC total\n", nfe,
                    total_ms, total_ms / nfe, (gmac_step * nfe) / 1000.0);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
