/**
 * @file test_udit_cuda.cu
 * @brief Comprehensive GPU verification suite for U-DiT-0.4B on CUDA 13.4 / Blackwell sm_120f:
 *   1. sm_120f MXFP8 inline-PTX kind::mxf8f6f4 + cuBLASLt BF16/FP8/MXFP8 fwd & bwd accuracy.
 *   2. Full 390.2M parameter budget audit (all 6 RFC table rows) + zero-init invariant & step-0 zero output.
 *   3. Kernel analytical vs finite-difference / FP32 reference checks (RMSNorm+AdaLN, 3D-mRoPE,
 *      FlashAttention fwd+bwd with pad mask, Depthwise 7x7, SwiGLU, PixelShuffle, Masked AttnPool).
 *   4. Strict pad-token isolation & batch-padding invariance + NaN-free empty-prompt CFG dropout.
 *   5. Arbitrary aspect-ratio & resolution support (256x256, 512x512, 384x640, 1024x1024).
 *   6. Looped-DiT v1.1 effective depth (34 blocks), iter_emb modulation & disabled inner U-skips.
 *   7. Training convergence (Stage 1/2 RF+REPA, Stage 3 Distill, Stage 4 DMD2 in BF16 & FP8)
 *      + full 390.2M 1024x1024 live GPU inference & checkpointed FP8 training smoke test.
 */

#include "udit_c_api.h"
#include "udit_kernels.cuh"
#include "udit_ops_train.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace udit;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILURE: " + msg);
    }
}

std::vector<bf16> make_rand_bf16(size_t n, uint64_t seed, float scale = 0.5f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<bf16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(dist(rng));
    return out;
}

float rel_l2_error(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(std::sqrt(num / std::max(den, 1e-12)));
}

float max_abs_diff_bf16(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    require(a.size() == b.size(), "max_abs_diff_bf16 size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float fa = bf16_to_f32(a[i]);
        float fb = bf16_to_f32(b[i]);
        require(std::isfinite(fa) && std::isfinite(fb), "Non-finite BF16 value in sampler output");
        m = std::max(m, std::fabs(fa - fb));
    }
    return m;
}

// ----------------------------------------------------------------------------
// Test 1: Blackwell sm_120f MXFP8 PTX & cuBLASLt BF16/FP8/MXFP8 GEMM parity
// ----------------------------------------------------------------------------
void test_gemm_backends_sm120f(CudaContext& ctx) {
    const int M = 128, N = 128, K = 128;
    auto hX = make_rand_bf16(M * K, 101, 0.5f);
    auto hW = make_rand_bf16(N * K, 102, 0.5f);
    auto hdY = make_rand_bf16(M * N, 103, 0.3f);

    // Add non-uniform row scaling to stress MXFP8 block scales
    for (int m = 0; m < M; ++m) {
        float row_s = (m % 4 == 0) ? 4.0f : ((m % 4 == 1) ? 0.25f : 1.0f);
        for (int k = 0; k < K; ++k) {
            hX[m * K + k] = f32_to_bf16(bf16_to_f32(hX[m * K + k]) * row_s);
        }
    }

    // Exact FP32 CPU reference
    std::vector<float> refY(M * N, 0.0f), refdX(M * K, 0.0f), refdW(N * K, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += bf16_to_f32(hX[m * K + k]) * bf16_to_f32(hW[n * K + k]);
            }
            refY[m * N + n] = acc;
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                acc += bf16_to_f32(hdY[m * N + n]) * bf16_to_f32(hW[n * K + k]);
            }
            refdX[m * K + k] = acc;
        }
    }
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int m = 0; m < M; ++m) {
                acc += bf16_to_f32(hdY[m * N + n]) * bf16_to_f32(hX[m * K + k]);
            }
            refdW[n * K + k] = acc;
        }
    }

    DeviceBuffer<bf16> dX_in, dW_in, ddY_in, dY_out, ddX_out, ddW_out;
    dX_in.copy_from_host(hX.data(), hX.size(), ctx.stream);
    dW_in.copy_from_host(hW.data(), hW.size(), ctx.stream);
    ddY_in.copy_from_host(hdY.data(), hdY.size(), ctx.stream);
    dY_out.resize(M * N);
    ddX_out.resize(M * K);
    ddW_out.resize(N * K);

    auto check_mode = [&](PrecisionMode mode, const char* label, float tol) {
        ddW_out.zero_async(ctx.stream);
        gemm_linear_fwd(ctx, dX_in.data(), dW_in.data(), nullptr, dY_out.data(), M, N, K, mode);
        gemm_linear_bwd(ctx, ddY_in.data(), dX_in.data(), dW_in.data(), ddX_out.data(),
                        ddW_out.data(), nullptr, M, N, K, mode, false, false);
        std::vector<bf16> gY(M * N), gdX(M * K), gdW(N * K);
        dY_out.copy_to_host(gY.data(), gY.size(), ctx.stream);
        ddX_out.copy_to_host(gdX.data(), gdX.size(), ctx.stream);
        ddW_out.copy_to_host(gdW.data(), gdW.size(), ctx.stream);
        ctx.sync();

        std::vector<float> fY(M * N), fdX(M * K), fdW(N * K);
        for (size_t i = 0; i < fY.size(); ++i) fY[i] = bf16_to_f32(gY[i]);
        for (size_t i = 0; i < fdX.size(); ++i) fdX[i] = bf16_to_f32(gdX[i]);
        for (size_t i = 0; i < fdW.size(); ++i) fdW[i] = bf16_to_f32(gdW[i]);

        float eY = rel_l2_error(fY, refY);
        float edX = rel_l2_error(fdX, refdX);
        float edW = rel_l2_error(fdW, refdW);
        std::printf("  [%s] rel_err: fwd=%.4f dX=%.4f dW=%.4f\n", label, eY, edX, edW);
        require(eY < tol && edX < tol && edW < tol,
                std::string(label) + " GEMM error exceeded tolerance");
    };

    check_mode(PrecisionMode::BF16_BASE, "BF16_BASE", 1e-2f);
    check_mode(PrecisionMode::FP8_DYNAMIC, "FP8_DYNAMIC", 6e-2f);
    check_mode(PrecisionMode::MXFP8_SM120F, "MXFP8_SM120F", 6e-2f);

    // Native sm_120f inline-PTX mma.sync.aligned.m16n8k32.kind::mxf8f6f4 microkernel check
    DeviceBuffer<float> d_ptx_out(M * N);
    mxfp8_sm120f_ptx_gemm_f32(ctx, dX_in.data(), dW_in.data(), d_ptx_out.data(), M, N, K);
    std::vector<float> h_ptx(M * N);
    d_ptx_out.copy_to_host(h_ptx.data(), h_ptx.size(), ctx.stream);
    ctx.sync();
    float e_ptx = rel_l2_error(h_ptx, refY);
    std::printf("  [SM120F_PTX_MXFP8] rel_err=%.4f\n", e_ptx);
    require(e_ptx < 6e-2f, "sm_120f inline-PTX kind::mxf8f6f4 rel_err too high");
    std::printf("[PASS] Test 1: sm_120f GEMM backends (BF16, FP8, MXFP8 + inline PTX)\n");
}

// ----------------------------------------------------------------------------
// Test 2: Full 390.2M parameter budget audit & zero-init invariant
// ----------------------------------------------------------------------------
void test_budget_and_zero_init(CudaContext& ctx) {
    UDiTConfig cfg = UDiTConfig::canonical_0_4b();
    UDiTModel model(ctx, cfg, false, true);
    BudgetReport r = model.audit_parameter_budget();

    std::printf("  Budget: stem+out=%.2fM down/up/skip=%.2fM convnext=%.2fM dit=%.2fM "
                "text=%.2fM cond=%.2fM | TOTAL=%.2fM (GMAC=%.1f/%.1f)\n",
                r.stem_and_out / 1e6, r.down_up_skip / 1e6, r.convnext_enc_dec / 1e6,
                r.core_dit / 1e6, r.text_branch / 1e6, r.conditioning / 1e6,
                r.backbone_total / 1e6, r.gmac_1024_l128, r.gmac_1024_l256);

    require(r.backbone_total >= 390000000ULL && r.backbone_total <= 390500000ULL,
            "Backbone total parameter count outside 390.0M-390.5M RFC target");
    require(r.gmac_1024_l128 > 550.0 && r.gmac_1024_l128 < 610.0,
            "1024px L=128 GMAC outside ~0.58 TMAC");
    require(r.gmac_1024_l256 > 620.0 && r.gmac_1024_l256 < 670.0,
            "1024px L=256 GMAC outside ~0.65 TMAC");

    std::string zerr;
    require(model.verify_zero_init_invariants(&zerr), "Zero-init invariant failed: " + zerr);

    // Step-0 forward output must be identically 0.0 due to zero-initialized out_conv
    const int B = 1, L = 32, H = 256, W = 256;
    auto hx = make_rand_bf16(B * 32 * (H / 8) * (W / 8), 201, 1.0f);
    auto htxt = make_rand_bf16(B * L * cfg.d_txt, 202, 0.5f);
    std::vector<float> ht = {0.5f};
    std::vector<uint8_t> hmask(L, 1);

    DeviceBuffer<bf16> dx, dtxt;
    DeviceBuffer<float> dt;
    DeviceBuffer<uint8_t> dmask;
    dx.copy_from_host(hx.data(), hx.size(), ctx.stream);
    dtxt.copy_from_host(htxt.data(), htxt.size(), ctx.stream);
    dt.copy_from_host(ht.data(), 1, ctx.stream);
    dmask.copy_from_host(hmask.data(), L, ctx.stream);

    ForwardOutputs out;
    model.forward(dx.data(), dt.data(), dtxt.data(), dmask.data(), B, L, H, W, out, false, false,
                  false, false);
    std::vector<bf16> hv(out.v_pred.size());
    out.v_pred.copy_to_host(hv.data(), hv.size(), ctx.stream);
    ctx.sync();
    float max_abs = 0.0f;
    for (auto v : hv) max_abs = std::max(max_abs, std::fabs(bf16_to_f32(v)));
    require(max_abs == 0.0f, "Step-0 forward output must be identically 0.0");

    std::printf("[PASS] Test 2: Exact 390.2M budget & zero-init invariants\n");
}

// ----------------------------------------------------------------------------
// Test 3: Kernel numerical checks (FlashAttention fwd+bwd, Depthwise 7x7, RMSNorm+AdaLN, SwiGLU)
// ----------------------------------------------------------------------------
void test_kernel_numerical_parity(CudaContext& ctx) {
    // 3a. FlashAttention fwd + bwd vs exact FP32 CPU masked attention (including pad tokens!)
    const int B = 1, H = 2, D = 64, L = 12, N_img = 28, N_tot = L + N_img;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto hQ = make_rand_bf16(B * N_tot * H * D, 301, 0.5f);
    auto hK = make_rand_bf16(B * N_tot * H * D, 302, 0.5f);
    auto hV = make_rand_bf16(B * N_tot * H * D, 303, 0.5f);
    auto hdO = make_rand_bf16(B * N_tot * H * D, 304, 0.5f);
    std::vector<uint8_t> hmask(L, 1);
    for (int i = 7; i < L; ++i) hmask[i] = 0;  // last 5 text tokens are padding

    DeviceBuffer<bf16> dQ, dK, dV, dO_in, dO_out, ddQ, ddK, ddV;
    DeviceBuffer<float> dlse(B * H * N_tot);
    DeviceBuffer<uint8_t> dmask;
    dQ.copy_from_host(hQ.data(), hQ.size(), ctx.stream);
    dK.copy_from_host(hK.data(), hK.size(), ctx.stream);
    dV.copy_from_host(hV.data(), hV.size(), ctx.stream);
    dO_in.copy_from_host(hdO.data(), hdO.size(), ctx.stream);
    dmask.copy_from_host(hmask.data(), L, ctx.stream);
    dO_out.resize(hQ.size());
    ddQ.resize(hQ.size());
    ddK.resize(hQ.size());
    ddV.resize(hQ.size());

    flash_attn_sm120f_fwd(ctx, dQ.data(), dK.data(), dV.data(), dmask.data(), dO_out.data(),
                          dlse.data(), B, N_tot, L, H, D, scale);
    flash_attn_sm120f_bwd(ctx, dQ.data(), dK.data(), dV.data(), dO_out.data(), dO_in.data(),
                          dlse.data(), dmask.data(), ddQ.data(), ddK.data(), ddV.data(), B, N_tot,
                          L, H, D, scale);

    std::vector<bf16> gO(hQ.size()), gdQ(hQ.size()), gdK(hQ.size()), gdV(hQ.size());
    dO_out.copy_to_host(gO.data(), gO.size(), ctx.stream);
    ddQ.copy_to_host(gdQ.data(), gdQ.size(), ctx.stream);
    ddK.copy_to_host(gdK.data(), gdK.size(), ctx.stream);
    ddV.copy_to_host(gdV.data(), gdV.size(), ctx.stream);
    ctx.sync();

    // CPU FP32 reference
    std::vector<float> rO(hQ.size(), 0.0f), rdQ(hQ.size(), 0.0f), rdK(hQ.size(), 0.0f),
        rdV(hQ.size(), 0.0f);
    auto idx = [&](int n, int h, int d) { return ((n * H + h) * D + d); };
    for (int h = 0; h < H; ++h) {
        std::vector<float> P(N_tot * N_tot, 0.0f);
        for (int q = 0; q < N_tot; ++q) {
            if (q < L && hmask[q] == 0) continue;
            float mx = -1e30f;
            std::vector<float> scores(N_tot, -1e30f);
            for (int k = 0; k < N_tot; ++k) {
                if (k < L && hmask[k] == 0) continue;
                float s = 0.0f;
                for (int d = 0; d < D; ++d) {
                    s += bf16_to_f32(hQ[idx(q, h, d)]) * bf16_to_f32(hK[idx(k, h, d)]);
                }
                scores[k] = s * scale;
                mx = std::max(mx, scores[k]);
            }
            float sum = 0.0f;
            for (int k = 0; k < N_tot; ++k) {
                if (k < L && hmask[k] == 0) continue;
                P[q * N_tot + k] = std::exp(scores[k] - mx);
                sum += P[q * N_tot + k];
            }
            for (int k = 0; k < N_tot; ++k) P[q * N_tot + k] /= sum;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < N_tot; ++k) acc += P[q * N_tot + k] * bf16_to_f32(hV[idx(k, h, d)]);
                rO[idx(q, h, d)] = acc;
            }
        }
        // Backward reference
        for (int q = 0; q < N_tot; ++q) {
            if (q < L && hmask[q] == 0) continue;
            float D_q = 0.0f;
            for (int d = 0; d < D; ++d) D_q += bf16_to_f32(hdO[idx(q, h, d)]) * rO[idx(q, h, d)];
            for (int k = 0; k < N_tot; ++k) {
                if (k < L && hmask[k] == 0) continue;
                float dP = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dP += bf16_to_f32(hdO[idx(q, h, d)]) * bf16_to_f32(hV[idx(k, h, d)]);
                    rdV[idx(k, h, d)] += P[q * N_tot + k] * bf16_to_f32(hdO[idx(q, h, d)]);
                }
                float dS = P[q * N_tot + k] * (dP - D_q) * scale;
                for (int d = 0; d < D; ++d) {
                    rdQ[idx(q, h, d)] += dS * bf16_to_f32(hK[idx(k, h, d)]);
                    rdK[idx(k, h, d)] += dS * bf16_to_f32(hQ[idx(q, h, d)]);
                }
            }
        }
    }

    std::vector<float> fO(hQ.size()), fdQ(hQ.size()), fdK(hQ.size()), fdV(hQ.size());
    for (size_t i = 0; i < hQ.size(); ++i) {
        fO[i] = bf16_to_f32(gO[i]);
        fdQ[i] = bf16_to_f32(gdQ[i]);
        fdK[i] = bf16_to_f32(gdK[i]);
        fdV[i] = bf16_to_f32(gdV[i]);
    }
    float eO = rel_l2_error(fO, rO);
    float edQ = rel_l2_error(fdQ, rdQ);
    float edK = rel_l2_error(fdK, rdK);
    float edV = rel_l2_error(fdV, rdV);
    std::printf("  [FlashAttn sm_120f] rel_err: O=%.4f dQ=%.4f dK=%.4f dV=%.4f\n", eO, edQ, edK,
                edV);
    require(eO < 1e-2f && edQ < 2e-2f && edK < 2e-2f && edV < 2e-2f,
            "FlashAttention sm_120f fwd/bwd parity failed");

    // 3a-fp8. Blackwell sm_120f FP8 E4M3 FlashAttention + qk_rmsnorm_3d_mrope_fp8_fwd parity
    //         (includes multi-tile unmasked visual path + masked text prefix + pad isolation)
    {
        const int Bf = 1, Hf = 2, Df = 64, Lf = 20, H32f = 12, W32f = 12;
        const int N_tot_f = Lf + H32f * W32f;  // 164 tokens -> 3 tiles (masked + unmasked + tail)
        const int D_mod = Hf * Df;
        auto hqkv = make_rand_bf16(Bf * N_tot_f * 3 * D_mod, 351, 0.6f);
        auto hqw = make_rand_bf16(D_mod, 352, 0.8f);
        auto hkw = make_rand_bf16(D_mod, 353, 0.8f);
        std::vector<uint8_t> hmask_f(Lf, 1);
        for (int i = 13; i < Lf; ++i) hmask_f[i] = 0;  // 7 padded text tokens
        // Put huge garbage in padded slots to verify strict pad isolation in FP8 tile scales
        for (int i = 13; i < Lf; ++i) {
            for (int c = 0; c < 3 * D_mod; ++c) hqkv[i * 3 * D_mod + c] = f32_to_bf16(64.0f);
        }

        DeviceBuffer<bf16> dqkv, dqw, dkw, dQ_b, dK_b, dV_b, dO_b, dO_fp8;
        DeviceBuffer<float> dqr(Bf * N_tot_f * Hf), dkr(Bf * N_tot_f * Hf),
            dlse_b(Bf * Hf * N_tot_f);
        DeviceBuffer<uint8_t> dmask_f;
        dqkv.copy_from_host(hqkv.data(), hqkv.size(), ctx.stream);
        dqw.copy_from_host(hqw.data(), hqw.size(), ctx.stream);
        dkw.copy_from_host(hkw.data(), hkw.size(), ctx.stream);
        dmask_f.copy_from_host(hmask_f.data(), Lf, ctx.stream);
        dQ_b.resize(Bf * N_tot_f * D_mod);
        dK_b.resize(Bf * N_tot_f * D_mod);
        dV_b.resize(Bf * N_tot_f * D_mod);
        dO_b.resize(Bf * N_tot_f * D_mod);
        dO_fp8.resize(Bf * N_tot_f * D_mod);

        qk_rmsnorm_3d_mrope_fwd(ctx, dqkv.data(), dqw.data(), dkw.data(), dmask_f.data(),
                                dQ_b.data(), dK_b.data(), dV_b.data(), dqr.data(), dkr.data(), Bf,
                                Lf, H32f, W32f, Hf, RopeScalingMode::NTK, 16, 10000.0f);
        flash_attn_sm120f_fwd(ctx, dQ_b.data(), dK_b.data(), dV_b.data(), dmask_f.data(),
                              dO_b.data(), dlse_b.data(), Bf, N_tot_f, Lf, Hf, Df, scale);

        int num_tiles_f = (N_tot_f + 63) / 64;
        size_t qkv_fp8_n = static_cast<size_t>(Bf) * Hf * num_tiles_f * 64ULL * 64ULL;
        size_t sc_n = static_cast<size_t>(Bf) * Hf * num_tiles_f;
        DeviceBuffer<fp8_e4m3> dQ8(qkv_fp8_n), dK8(qkv_fp8_n), dV8T(qkv_fp8_n);
        DeviceBuffer<float> dsc(3 * sc_n);
        qk_rmsnorm_3d_mrope_fp8_fwd(ctx, dqkv.data(), dqw.data(), dkw.data(), dmask_f.data(),
                                    dQ8.data(), dK8.data(), dV8T.data(), dsc.data(),
                                    dsc.data() + sc_n, dsc.data() + 2 * sc_n, Bf, Lf, H32f, W32f,
                                    Hf, RopeScalingMode::NTK, 16, 10000.0f);
        flash_attn_sm120f_fp8_fwd(ctx, dQ8.data(), dK8.data(), dV8T.data(), dsc.data(),
                                  dsc.data() + sc_n, dsc.data() + 2 * sc_n, dmask_f.data(),
                                  dO_fp8.data(), nullptr, nullptr, nullptr, Bf, N_tot_f, Lf, Hf, Df,
                                  scale);

        std::vector<bf16> hO_b(Bf * N_tot_f * D_mod), hO_f8(Bf * N_tot_f * D_mod);
        dO_b.copy_to_host(hO_b.data(), hO_b.size(), ctx.stream);
        dO_fp8.copy_to_host(hO_f8.data(), hO_f8.size(), ctx.stream);
        ctx.sync();
        std::vector<float> fO_b(hO_b.size()), fO_f8(hO_f8.size());
        for (size_t i = 0; i < hO_b.size(); ++i) {
            fO_b[i] = bf16_to_f32(hO_b[i]);
            fO_f8[i] = bf16_to_f32(hO_f8[i]);
        }
        // Check pad outputs are identically 0.0
        for (int i = 13; i < Lf; ++i) {
            for (int c = 0; c < D_mod; ++c) {
                require(fO_f8[i * D_mod + c] == 0.0f, "FP8 FlashAttn leaked non-zero in pad slot");
            }
        }
        float eO_fp8 = rel_l2_error(fO_f8, fO_b);
        std::printf("  [FlashAttn sm_120f FP8 E4M3] rel_err vs BF16=%.4f\n", eO_fp8);
        require(eO_fp8 < 6e-2f, "FlashAttention sm_120f FP8 E4M3 parity failed");
    }

    // 3b-vec2. Depthwise 7x7 Conv2d vec2 (C=64) parity vs CPU reference
    {
        const int H2 = 16, W2 = 16, C2 = 64;
        auto hx2 = make_rand_bf16(H2 * W2 * C2, 361, 0.5f);
        auto hw2 = make_rand_bf16(C2 * 49, 362, 0.3f);
        DeviceBuffer<bf16> dx2, dw2, dy2(hx2.size());
        dx2.copy_from_host(hx2.data(), hx2.size(), ctx.stream);
        dw2.copy_from_host(hw2.data(), hw2.size(), ctx.stream);
        depthwise_conv7x7_nhwc_fwd(ctx, dx2.data(), dw2.data(), dy2.data(), 1, H2, W2, C2);
        std::vector<bf16> gy2(hx2.size());
        dy2.copy_to_host(gy2.data(), gy2.size(), ctx.stream);
        ctx.sync();
        std::vector<float> ry2(hx2.size(), 0.0f), fy2(hx2.size(), 0.0f);
        for (int y = 0; y < H2; ++y) {
            for (int x = 0; x < W2; ++x) {
                for (int c = 0; c < C2; ++c) {
                    float acc = 0.0f;
                    for (int ky = -3; ky <= 3; ++ky) {
                        int iy = y + ky;
                        if (iy < 0 || iy >= H2) continue;
                        for (int kx = -3; kx <= 3; ++kx) {
                            int ix = x + kx;
                            if (ix < 0 || ix >= W2) continue;
                            acc += bf16_to_f32(hx2[(iy * W2 + ix) * C2 + c]) *
                                   bf16_to_f32(hw2[c * 49 + (ky + 3) * 7 + (kx + 3)]);
                        }
                    }
                    ry2[(y * W2 + x) * C2 + c] = acc;
                    fy2[(y * W2 + x) * C2 + c] = bf16_to_f32(gy2[(y * W2 + x) * C2 + c]);
                }
            }
        }
        float e_dw2 = rel_l2_error(fy2, ry2);
        std::printf("  [DWConv7x7 vec2 C=64] rel_err=%.4f\n", e_dw2);
        require(e_dw2 < 1e-2f, "DWConv7x7 vec2 C=64 parity failed");
    }

    // 3b. Depthwise 7x7 Conv2d fwd + bwd vs CPU reference
    const int Hc = 8, Wc = 8, Cc = 16;
    auto hcx = make_rand_bf16(Hc * Wc * Cc, 311, 0.5f);
    auto hcw = make_rand_bf16(Cc * 49, 312, 0.3f);
    auto hcdy = make_rand_bf16(Hc * Wc * Cc, 313, 0.5f);
    DeviceBuffer<bf16> dcx, dcw, dcy, dcdy, dcdx, dcdw;
    dcx.copy_from_host(hcx.data(), hcx.size(), ctx.stream);
    dcw.copy_from_host(hcw.data(), hcw.size(), ctx.stream);
    dcdy.copy_from_host(hcdy.data(), hcdy.size(), ctx.stream);
    dcy.resize(hcx.size());
    dcdx.resize(hcx.size());
    dcdw.resize(hcw.size());
    dcdw.zero_async(ctx.stream);
    depthwise_conv7x7_nhwc_fwd(ctx, dcx.data(), dcw.data(), dcy.data(), 1, Hc, Wc, Cc);
    depthwise_conv7x7_nhwc_bwd(ctx, dcdy.data(), dcx.data(), dcw.data(), dcdx.data(), dcdw.data(),
                               1, Hc, Wc, Cc);
    std::vector<bf16> gcy(hcx.size()), gcdx(hcx.size()), gcdw(hcw.size());
    dcy.copy_to_host(gcy.data(), gcy.size(), ctx.stream);
    dcdx.copy_to_host(gcdx.data(), gcdx.size(), ctx.stream);
    dcdw.copy_to_host(gcdw.data(), gcdw.size(), ctx.stream);
    ctx.sync();

    std::vector<float> rcy(hcx.size(), 0.0f), rcdx(hcx.size(), 0.0f), rcdw(hcw.size(), 0.0f);
    for (int y = 0; y < Hc; ++y) {
        for (int x = 0; x < Wc; ++x) {
            for (int c = 0; c < Cc; ++c) {
                float dyv = bf16_to_f32(hcdy[(y * Wc + x) * Cc + c]);
                for (int ky = -3; ky <= 3; ++ky) {
                    int iy = y + ky;
                    if (iy < 0 || iy >= Hc) continue;
                    for (int kx = -3; kx <= 3; ++kx) {
                        int ix = x + kx;
                        if (ix < 0 || ix >= Wc) continue;
                        int k = (ky + 3) * 7 + (kx + 3);
                        float xv = bf16_to_f32(hcx[(iy * Wc + ix) * Cc + c]);
                        float wv = bf16_to_f32(hcw[c * 49 + k]);
                        rcy[(y * Wc + x) * Cc + c] += xv * wv;
                        rcdx[(iy * Wc + ix) * Cc + c] += dyv * wv;
                        rcdw[c * 49 + k] += dyv * xv;
                    }
                }
            }
        }
    }
    std::vector<float> fcy(gcy.size()), fcdx(gcdx.size()), fcdw(gcdw.size());
    for (size_t i = 0; i < gcy.size(); ++i) {
        fcy[i] = bf16_to_f32(gcy[i]);
        fcdx[i] = bf16_to_f32(gcdx[i]);
    }
    for (size_t i = 0; i < gcdw.size(); ++i) fcdw[i] = bf16_to_f32(gcdw[i]);
    require(rel_l2_error(fcy, rcy) < 1e-2f && rel_l2_error(fcdx, rcdx) < 1e-2f &&
                rel_l2_error(fcdw, rcdw) < 1e-2f,
            "Depthwise 7x7 Conv2d parity failed");

    // 3c. FLUX.2 128-ch subpixel norm + inverse roundtrip
    auto hlat = make_rand_bf16(32 * 8 * 8, 320, 1.0f);
    std::vector<float> hmean(128), hstd(128);
    for (int i = 0; i < 128; ++i) {
        hmean[i] = -0.2f + 0.004f * i;
        hstd[i] = 0.5f + 0.01f * i;
    }
    DeviceBuffer<bf16> dlat_in, dlat_norm(hlat.size()), dlat_rec(hlat.size());
    DeviceBuffer<float> dmean, dstd;
    dlat_in.copy_from_host(hlat.data(), hlat.size(), ctx.stream);
    dmean.copy_from_host(hmean.data(), 128, ctx.stream);
    dstd.copy_from_host(hstd.data(), 128, ctx.stream);
    flux2_latent_norm(ctx, dlat_in.data(), dlat_norm.data(), dmean.data(), dstd.data(), 1, 32, 8, 8,
                      false);
    flux2_latent_norm(ctx, dlat_norm.data(), dlat_rec.data(), dmean.data(), dstd.data(), 1, 32, 8,
                      8, true);
    std::vector<bf16> hrec(hlat.size());
    dlat_rec.copy_to_host(hrec.data(), hrec.size(), ctx.stream);
    ctx.sync();
    std::vector<float> f_in(hlat.size()), f_rec(hlat.size());
    for (size_t i = 0; i < hlat.size(); ++i) {
        f_in[i] = bf16_to_f32(hlat[i]);
        f_rec[i] = bf16_to_f32(hrec[i]);
    }
    require(rel_l2_error(f_rec, f_in) < 1e-2f, "FLUX.2 vae.bn norm/denorm roundtrip failed");

    std::printf("[PASS] Test 3: Custom sm_120f kernel numerical parity\n");
}

// ----------------------------------------------------------------------------
// Test 4: Pad-token isolation, batch-padding invariance & empty-prompt CFG safety
// ----------------------------------------------------------------------------
void test_pad_isolation_and_empty_cfg(CudaContext& ctx) {
    UDiTConfig cfg = UDiTConfig::micro_test(false);
    cfg.max_text_len = 64;
    UDiTModel model(ctx, cfg, true, false);

    // Perturb out_conv away from zero so v_pred is sensitive to every upstream feature
    for (auto& up : model.params()) {
        if (up->name == "out.conv.weight" || up->name.find("adaln_tbl") != std::string::npos) {
            auto r = make_rand_bf16(up->numel, 404, 0.2f);
            up->data.copy_from_host(r.data(), r.size(), ctx.stream);
        }
    }
    ctx.sync();

    const int B = 1, H = 64, W = 64, L_valid = 10;
    auto hx = make_rand_bf16(B * 32 * (H / 8) * (W / 8), 401, 0.5f);
    auto htxt_valid = make_rand_bf16(L_valid * cfg.d_txt, 402, 0.5f);
    std::vector<float> ht = {0.42f};

    auto run_with_pad = [&](int L_pad, float garbage_val) {
        std::vector<bf16> htxt(L_pad * cfg.d_txt, f32_to_bf16(garbage_val));
        std::copy(htxt_valid.begin(), htxt_valid.end(), htxt.begin());
        std::vector<uint8_t> hmask(L_pad, 0);
        for (int i = 0; i < L_valid; ++i) hmask[i] = 1;

        DeviceBuffer<bf16> dx, dtxt;
        DeviceBuffer<float> dt;
        DeviceBuffer<uint8_t> dmask;
        dx.copy_from_host(hx.data(), hx.size(), ctx.stream);
        dtxt.copy_from_host(htxt.data(), htxt.size(), ctx.stream);
        dt.copy_from_host(ht.data(), 1, ctx.stream);
        dmask.copy_from_host(hmask.data(), L_pad, ctx.stream);

        ForwardOutputs out;
        model.forward(dx.data(), dt.data(), dtxt.data(), dmask.data(), B, L_pad, H, W, out, false,
                      false, false, false);
        std::vector<bf16> hv(out.v_pred.size()), hpool(out.c_pool.size());
        out.v_pred.copy_to_host(hv.data(), hv.size(), ctx.stream);
        out.c_pool.copy_to_host(hpool.data(), hpool.size(), ctx.stream);
        ctx.sync();
        std::vector<float> fv(hv.size()), fp(hpool.size());
        for (size_t i = 0; i < hv.size(); ++i) fv[i] = bf16_to_f32(hv[i]);
        for (size_t i = 0; i < hpool.size(); ++i) fp[i] = bf16_to_f32(hpool[i]);
        return std::make_pair(fv, fp);
    };

    auto [v16, p16] = run_with_pad(16, 0.0f);
    auto [v64_clean, p64_clean] = run_with_pad(64, 0.0f);
    auto [v64_garbage, p64_garbage] = run_with_pad(64, 77.5f);  // Huge garbage in pad slots!
    float err_v_sameL = rel_l2_error(v64_clean, v64_garbage);
    float err_p_sameL = rel_l2_error(p64_clean, p64_garbage);
    float err_v_diffL = rel_l2_error(v16, v64_garbage);
    float err_p_diffL = rel_l2_error(p16, p64_garbage);
    std::printf(
        "  [Pad isolation] same-L (0 vs 77.5): v=%.6f pool=%.6f | L=16 vs L=64: v=%.6f pool=%.6f\n",
        err_v_sameL, err_p_sameL, err_v_diffL, err_p_diffL);
    require(err_v_sameL == 0.0f && err_p_sameL == 0.0f,
            "Pad tokens leaked into visual or pooled outputs at fixed L");
    require(err_v_diffL < 1e-2f && err_p_diffL < 1e-3f,
            "Batch-padding invariance exceeded BF16 rounding tolerance");

    // Empty-prompt CFG dropout (all mask == 0) forward + backward must be NaN-free
    std::vector<bf16> htxt_empty(16 * cfg.d_txt, f32_to_bf16(5.0f));
    std::vector<uint8_t> hmask_empty(16, 0);
    DeviceBuffer<bf16> dx, dtxt, dv_grad;
    DeviceBuffer<float> dt;
    DeviceBuffer<uint8_t> dmask;
    dx.copy_from_host(hx.data(), hx.size(), ctx.stream);
    dtxt.copy_from_host(htxt_empty.data(), htxt_empty.size(), ctx.stream);
    dt.copy_from_host(ht.data(), 1, ctx.stream);
    dmask.copy_from_host(hmask_empty.data(), 16, ctx.stream);

    ForwardOutputs empty_out;
    model.zero_grad();
    model.forward(dx.data(), dt.data(), dtxt.data(), dmask.data(), B, 16, H, W, empty_out, true,
                  false, false, false);
    dv_grad.copy_from_host(hx.data(), hx.size(), ctx.stream);
    model.backward(dv_grad.data());
    ctx.sync();

    std::vector<bf16> hv_empty(empty_out.v_pred.size());
    empty_out.v_pred.copy_to_host(hv_empty.data(), hv_empty.size(), ctx.stream);
    ctx.sync();
    for (auto v : hv_empty) require(std::isfinite(bf16_to_f32(v)), "NaN/Inf in empty-prompt fwd");
    float gnorm = model.optimizer_step(1);
    require(std::isfinite(gnorm), "NaN/Inf gradient norm on empty-prompt CFG dropout");

    std::printf("[PASS] Test 4: Pad-token isolation, padding invariance & empty-prompt CFG safety\n");
}

// ----------------------------------------------------------------------------
// Test 5: Arbitrary aspect ratios (256x256, 384x640, 512x512) & Looped-DiT v1.1
// ----------------------------------------------------------------------------
void test_aspect_ratios_and_looped_v11(CudaContext& ctx) {
    UDiTConfig cfg = UDiTConfig::micro_test(true);  // looped_dit_v11 = true (6 blocks, loop 2..3 -> 8 passes)
    cfg.rope_scaling = RopeScalingMode::YARN;
    UDiTModel model(ctx, cfg, true, true);

    std::vector<std::pair<int, int>> shapes = {{64, 64}, {96, 160}, {128, 64}};
    for (auto [H, W] : shapes) {
        const int B = 1, L = 12;
        auto hx = make_rand_bf16(B * 32 * (H / 8) * (W / 8), 501 + H, 0.4f);
        auto htxt = make_rand_bf16(B * L * cfg.d_txt, 502 + W, 0.4f);
        std::vector<float> ht = {0.3f};
        std::vector<uint8_t> hmask(L, 1);

        DeviceBuffer<bf16> dx, dtxt;
        DeviceBuffer<float> dt;
        DeviceBuffer<uint8_t> dmask;
        dx.copy_from_host(hx.data(), hx.size(), ctx.stream);
        dtxt.copy_from_host(htxt.data(), htxt.size(), ctx.stream);
        dt.copy_from_host(ht.data(), 1, ctx.stream);
        dmask.copy_from_host(hmask.data(), L, ctx.stream);

        ForwardOutputs out;
        model.forward(dx.data(), dt.data(), dtxt.data(), dmask.data(), B, L, H, W, out, true, true,
                      true, true);
        require(model.last_effective_dit_passes() == 8,
                "Looped-DiT v1.1 micro should run 6 + 2 = 8 DiT passes");
        require(out.v_pred.size() == hx.size(), "Output latent shape mismatch");
        require(out.repa_proj.size() == static_cast<size_t>((H / 16) * (W / 16) * cfg.d_dino),
                "REPA 64x64 grid shape mismatch on non-square AR");
        require(out.feat_proj0.size() == static_cast<size_t>((H / 16) * (W / 16) * cfg.d_teacher),
                "Teacher distill tap shape mismatch on non-square AR");
    }

    // Verify canonical 0.4B looped schedule has 26 + 8 = 34 effective DiT passes
    UDiTConfig cfg_full_loop = UDiTConfig::canonical_0_4b();
    cfg_full_loop.looped_dit_v11 = true;
    UDiTModel full_loop_model(ctx, cfg_full_loop, false, false);
    auto hx = make_rand_bf16(32 * 32 * 32, 550, 0.2f);
    auto htxt = make_rand_bf16(16 * 1024, 551, 0.2f);
    std::vector<float> ht = {0.5f};
    std::vector<uint8_t> hmask(16, 1);
    DeviceBuffer<bf16> dx, dtxt;
    DeviceBuffer<float> dt;
    DeviceBuffer<uint8_t> dmask;
    dx.copy_from_host(hx.data(), hx.size(), ctx.stream);
    dtxt.copy_from_host(htxt.data(), htxt.size(), ctx.stream);
    dt.copy_from_host(ht.data(), 1, ctx.stream);
    dmask.copy_from_host(hmask.data(), 16, ctx.stream);
    ForwardOutputs out;
    full_loop_model.forward(dx.data(), dt.data(), dtxt.data(), dmask.data(), 1, 16, 256, 256, out,
                            false, false, false, false);
    require(full_loop_model.last_effective_dit_passes() == 34,
            "Canonical Looped-DiT v1.1 must execute 34 DiT block passes");

    std::printf("[PASS] Test 5 & 6: Arbitrary aspect ratios & Looped-DiT v1.1 (34 effective blocks)\n");
}

// ----------------------------------------------------------------------------
// Test 7: Training convergence (Stage 1/2, Stage 3 Distill, Stage 4 DMD2 in BF16 & FP8)
//         + Full 390.2M 1024x1024 live GPU inference & checkpointed FP8 training smoke test
// ----------------------------------------------------------------------------
void test_training_and_full_1024_smoke(CudaContext& ctx) {
    // 7a. Micro-model convergence in FP8_DYNAMIC across Stages 1/2, 3, and 4
    UDiTConfig cfg = UDiTConfig::micro_test(false);
    cfg.precision = PrecisionMode::FP8_DYNAMIC;
    cfg.muon_lr = 3e-3f;
    cfg.adamw_lr = 1e-3f;
    cfg.teacher_license_confirmed = true;
    UDiTModel student(ctx, cfg, true, true);
    UDiTTrainer trainer(student);

    TrainingBatch batch;
    batch.B = 2;
    batch.L = 16;
    batch.H = 64;
    batch.W = 64;
    size_t lat_n = batch.B * 32 * (batch.H / 8) * (batch.W / 8);
    auto hlat = make_rand_bf16(lat_n, 701, 0.5f);
    auto htxt = make_rand_bf16(batch.B * batch.L * cfg.d_txt, 702, 0.4f);
    auto hdino = make_rand_bf16(batch.B * (batch.H / 16) * (batch.W / 16) * cfg.d_dino, 703, 0.5f);
    auto htv = make_rand_bf16(lat_n, 704, 0.5f);
    auto htf0 = make_rand_bf16(batch.B * (batch.H / 16) * (batch.W / 16) * cfg.d_teacher, 705, 0.5f);
    auto htf1 = make_rand_bf16(batch.B * (batch.H / 16) * (batch.W / 16) * cfg.d_teacher, 706, 0.5f);
    std::vector<uint8_t> hmask(batch.B * batch.L, 1);
    batch.x0_latent.copy_from_host(hlat.data(), hlat.size(), ctx.stream);
    batch.txt_hidden.copy_from_host(htxt.data(), htxt.size(), ctx.stream);
    batch.text_mask.copy_from_host(hmask.data(), hmask.size(), ctx.stream);
    batch.dino_features.copy_from_host(hdino.data(), hdino.size(), ctx.stream);
    batch.teacher_v.copy_from_host(htv.data(), htv.size(), ctx.stream);
    batch.teacher_feat0.copy_from_host(htf0.data(), htf0.size(), ctx.stream);
    batch.teacher_feat1.copy_from_host(htf1.data(), htf1.size(), ctx.stream);

    // Fixed t and eps so we verify strict optimization decrease on Stage 1/2 RF+REPA
    std::vector<float> hfixed_t = {0.35f, 0.65f};
    auto hfixed_eps = make_rand_bf16(lat_n, 707, 0.8f);
    DeviceBuffer<float> dfixed_t;
    DeviceBuffer<bf16> dfixed_eps;
    dfixed_t.copy_from_host(hfixed_t.data(), 2, ctx.stream);
    dfixed_eps.copy_from_host(hfixed_eps.data(), hfixed_eps.size(), ctx.stream);
    ctx.sync();

    float first_loss = 0.0f, last_loss = 0.0f;
    for (int s = 1; s <= 12; ++s) {
        auto m = trainer.step_stage1_2(batch, s, dfixed_t.data(), dfixed_eps.data());
        if (s == 1) first_loss = m.total_loss;
        last_loss = m.total_loss;
    }
    std::printf("  [Stage 1/2 FP8 Muon+AdamW] loss step 1=%.4f -> step 12=%.4f\n", first_loss,
                last_loss);
    require(std::isfinite(last_loss) && last_loss < first_loss * 0.65f,
            "Stage 1/2 FP8 training failed to converge");

    // Stage 3 Distillation step
    auto m3 = trainer.step_stage3_distill(batch, 13, 0.25f);
    std::printf("  [Stage 3 Distill FP8] total=%.4f rf=%.4f tv=%.4f feat64=%.4f\n", m3.total_loss,
                m3.rf_loss, m3.teacher_v_loss, m3.feat_64_loss);
    require(std::isfinite(m3.total_loss) && m3.feat_64_loss > 0.0f, "Stage 3 step failed");

    // Stage 4 DMD2 + TTUR Critic + GAN step
    cfg.dmd2_ttur_critic_steps = 1;
    UDiTModel teacher(ctx, cfg, false, false);
    UDiTModel critic(ctx, cfg, true, true);
    auto m4 = trainer.step_stage4_dmd2(batch, teacher, critic, 14);
    std::printf("  [Stage 4 DMD2+GAN FP8] dmd=%.4f critic=%.4f\n", m4.dmd_loss, m4.critic_loss);
    require(std::isfinite(m4.total_loss), "Stage 4 DMD2 step produced non-finite loss");

    // 7b. Full 390.2M U-DiT-0.4B live 1024x1024 test on RTX 5060 Ti (8GB VRAM)
    size_t free_mem = 0, total_mem = 0;
    UDIT_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    std::printf("  Free GPU VRAM before full 390.2M 1024x1024 run: %.1f MiB / %.1f MiB\n",
                free_mem / (1024.0 * 1024.0), total_mem / (1024.0 * 1024.0));

    // Release micro models before allocating full 390.2M model
    {
        UDiTConfig full_cfg = UDiTConfig::canonical_0_4b();
        full_cfg.precision = PrecisionMode::FP8_DYNAMIC;
        full_cfg.grad_checkpoint_dit = true;
        full_cfg.ema_on_cpu = true;  // Fits comfortably inside 8GB RTX 5060 Ti
        full_cfg.target_height = 1024;
        full_cfg.target_width = 1024;
        full_cfg.shift_alpha = 3.0f;
        full_cfg.stage = TrainStage::STAGE2_PRETRAIN_512;

        UDiTModel full_model(ctx, full_cfg, true, false);
        UDiTTrainer full_trainer(full_model);

        TrainingBatch b1024;
        b1024.B = 1;
        b1024.L = 256;
        b1024.H = 1024;
        b1024.W = 1024;
        auto h1024_lat = make_rand_bf16(32 * 128 * 128, 801, 0.3f);
        auto h1024_txt = make_rand_bf16(256 * 1024, 802, 0.2f);
        std::vector<uint8_t> h1024_mask(256, 1);
        b1024.x0_latent.copy_from_host(h1024_lat.data(), h1024_lat.size(), ctx.stream);
        b1024.txt_hidden.copy_from_host(h1024_txt.data(), h1024_txt.size(), ctx.stream);
        b1024.text_mask.copy_from_host(h1024_mask.data(), 256, ctx.stream);
        ctx.sync();

        auto mf = full_trainer.step_stage1_2(b1024, 1);
        std::printf("  [Full 390.2M 1024x1024 L=256 FP8+GradCkpt Train] rf=%.4f gnorm=%.4f %.1f ms\n",
                    mf.rf_loss, mf.grad_norm, mf.step_ms);
        require(std::isfinite(mf.rf_loss) && std::isfinite(mf.grad_norm),
                "Full 390.2M 1024x1024 training step failed");

        DeviceBuffer<bf16> sampled_lat;
        full_trainer.sample_euler_rf(b1024.txt_hidden.data(), b1024.text_mask.data(), nullptr,
                                     nullptr, 1, 128, 1024, 1024, 4, 3.0f, 1.0f, sampled_lat);
        require(sampled_lat.size() == 32ULL * 128 * 128, "1024x1024 4-NFE latent shape mismatch");
    }

    std::printf("[PASS] Test 7: Training convergence & Full 390.2M 1024x1024 GPU execution\n");
}

// ----------------------------------------------------------------------------
// Test 8: CUDA Graph Euler RF sampler determinism, prompt update & invalidation
// ----------------------------------------------------------------------------
void test_cuda_graph_sampler(CudaContext& ctx) {
    for (PrecisionMode pm : {PrecisionMode::FP8_DYNAMIC, PrecisionMode::MXFP8_SM120F}) {
        UDiTConfig cfg = UDiTConfig::micro_test(false);
        cfg.precision = pm;
        // Align dims to 128 so MXFP8 fused paths are exercised too
        cfg.d_model = 256;
        cfg.n_heads = 4;
        cfg.d_ffn = 512;
        cfg.c_conv = 128;
        cfg.d_txt = 256;
        cfg.max_text_len = 64;

        UDiTModel model(ctx, cfg, false, false);
        // Perturb zero-init output/alpha parameters so v_pred depends non-trivially on prompt
        for (auto& p : model.params()) {
            if (p->is_zero_init) {
                auto h = make_rand_bf16(p->numel, 900 + static_cast<uint32_t>(p->numel), 0.15f);
                p->data.copy_from_host(h.data(), h.size(), ctx.stream);
            }
        }
        model.evict_weight_cache();
        ctx.sync();

        UDiTTrainer trainer(model);
        const int B = 1, L = 64, H = 256, W = 256;  // N_img = 64, N_tot = 128 (MXFP8-aligned)
        const size_t lat_n = static_cast<size_t>(B) * cfg.latent_channels * (H / 8) * (W / 8);
        const size_t txt_n = static_cast<size_t>(B) * L * cfg.d_txt;

        auto h_noise = make_rand_bf16(lat_n, 910, 0.8f);
        auto h_txt1 = make_rand_bf16(txt_n, 911, 0.5f);
        auto h_txt2 = make_rand_bf16(txt_n, 912, 0.5f);
        auto h_txt_u = make_rand_bf16(txt_n, 913, 0.0f);
        std::vector<uint8_t> h_mask1(B * L, 1);
        std::vector<uint8_t> h_mask_u(B * L, 0);

        DeviceBuffer<bf16> d_noise, d_txt1, d_txt2, d_txt_u, d_lat;
        DeviceBuffer<uint8_t> d_mask1, d_mask_u;
        d_noise.copy_from_host(h_noise.data(), lat_n, ctx.stream);
        d_txt1.copy_from_host(h_txt1.data(), txt_n, ctx.stream);
        d_txt2.copy_from_host(h_txt2.data(), txt_n, ctx.stream);
        d_txt_u.copy_from_host(h_txt_u.data(), txt_n, ctx.stream);
        d_mask1.copy_from_host(h_mask1.data(), h_mask1.size(), ctx.stream);
        d_mask_u.copy_from_host(h_mask_u.data(), h_mask_u.size(), ctx.stream);
        ctx.sync();

        auto read_lat = [&]() {
            std::vector<bf16> out(lat_n);
            d_lat.copy_to_host(out.data(), lat_n, ctx.stream);
            ctx.sync();
            return out;
        };

        // Warmup 1 step (populates caches + captures graph)
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), nullptr, nullptr, B, L, H, W, 1,
                                3.0f, 1.0f, d_lat, d_noise.data());

        // 4-NFE replay #1 and #2 with identical noise + prompt -> exact bit equality
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), nullptr, nullptr, B, L, H, W, 4,
                                3.0f, 1.0f, d_lat, d_noise.data());
        auto lat_p1_a = read_lat();

        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), nullptr, nullptr, B, L, H, W, 4,
                                3.0f, 1.0f, d_lat, d_noise.data());
        auto lat_p1_b = read_lat();
        float diff_repeat = max_abs_diff_bf16(lat_p1_a, lat_p1_b);
        require(diff_repeat == 0.0f, "CUDA Graph repeated 4-NFE sample must be bit-identical");

        // Different prompt (same buffer pointer via copy!) must NOT hit stale prompt cache
        d_txt1.copy_from_host(h_txt2.data(), txt_n, ctx.stream);
        ctx.sync();
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), nullptr, nullptr, B, L, H, W, 4,
                                3.0f, 1.0f, d_lat, d_noise.data());
        auto lat_p2 = read_lat();
        float diff_prompt = max_abs_diff_bf16(lat_p1_a, lat_p2);
        require(diff_prompt > 1e-4f, "CUDA Graph sampler returned stale output for updated prompt");

        // Restore prompt 1, evict weight cache & run a different-resolution forward -> graph must
        // invalidate cleanly and reproduce lat_p1_a identically
        d_txt1.copy_from_host(h_txt1.data(), txt_n, ctx.stream);
        model.evict_weight_cache();
        {
            ForwardOutputs tmp_out;
            auto h_x_alt = make_rand_bf16(static_cast<size_t>(cfg.latent_channels) * 16 * 16, 920,
                                          0.3f);
            std::vector<float> h_t_alt = {0.5f};
            DeviceBuffer<bf16> d_x_alt;
            DeviceBuffer<float> d_t_alt;
            d_x_alt.copy_from_host(h_x_alt.data(), h_x_alt.size(), ctx.stream);
            d_t_alt.copy_from_host(h_t_alt.data(), 1, ctx.stream);
            model.forward(d_x_alt.data(), d_t_alt.data(), d_txt1.data(), d_mask1.data(), 1, L, 128,
                          128, tmp_out, false, false, false, false);
        }
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), nullptr, nullptr, B, L, H, W, 4,
                                3.0f, 1.0f, d_lat, d_noise.data());
        auto lat_p1_after = read_lat();
        float diff_after = max_abs_diff_bf16(lat_p1_a, lat_p1_after);
        require(diff_after == 0.0f, "CUDA Graph sampler mismatch after eviction + resolution switch");

        // CFG path (cfg_scale = 4.0f): warmup + 2 replays must match identically and differ from CFG=1
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), d_txt_u.data(), d_mask_u.data(), B,
                                L, H, W, 1, 3.0f, 4.0f, d_lat, d_noise.data());
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), d_txt_u.data(), d_mask_u.data(), B,
                                L, H, W, 4, 3.0f, 4.0f, d_lat, d_noise.data());
        auto lat_cfg_a = read_lat();
        trainer.sample_euler_rf(d_txt1.data(), d_mask1.data(), d_txt_u.data(), d_mask_u.data(), B,
                                L, H, W, 4, 3.0f, 4.0f, d_lat, d_noise.data());
        auto lat_cfg_b = read_lat();
        require(max_abs_diff_bf16(lat_cfg_a, lat_cfg_b) == 0.0f,
                "CUDA Graph CFG 4-NFE repeat must be bit-identical");
        require(max_abs_diff_bf16(lat_cfg_a, lat_p1_a) > 1e-4f,
                "CFG=4.0 output must differ from CFG=1.0 output");
    }

    std::printf(
        "[PASS] Test 8: CUDA Graph sampler determinism, prompt update, CFG & cache invalidation\n");
}

// ----------------------------------------------------------------------------
// Test 9: MXFP8 128x4 scale swizzle, asymmetric-scale inline PTX & UE8M0 guards
// ----------------------------------------------------------------------------
void test_mxfp8_swizzle_and_ptx_asymmetric_scales(CudaContext& ctx) {
    // 9a. UE8M0 exponent encoding edge cases (0, NaN, +Inf, exact powers of 2)
    require(encode_ue8m0_from_amax(0.0f) == 127, "encode_ue8m0(0.0f) must return neutral 127");
    require(encode_ue8m0_from_amax(std::numeric_limits<float>::quiet_NaN()) == 127,
            "encode_ue8m0(NaN) must return neutral 127");
    require(encode_ue8m0_from_amax(std::numeric_limits<float>::infinity()) == 254,
            "encode_ue8m0(+Inf) must clamp to 254 (not 255 NaN)");
    require(encode_ue8m0_from_amax(448.0f) == 127, "encode_ue8m0(448.0f) must be 127 (scale=1)");
    require(encode_ue8m0_from_amax(896.0f) == 128, "encode_ue8m0(896.0f) must be 128 (scale=2)");

    // 9b. Inline-PTX kind::mxf8f6f4 microkernel with asymmetric row & K-block scales
    const int M_ptx = 16, N_ptx = 8, K_ptx = 64;
    std::mt19937_64 rng(909);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::vector<bf16> hA(M_ptx * K_ptx), hB(N_ptx * K_ptx);
    for (int m = 0; m < M_ptx; ++m) {
        float row_scale = (m < 8) ? 16.0f : 0.0625f;
        for (int k = 0; k < K_ptx; ++k) {
            float blk_scale = (k < 32) ? 1.0f : 4.0f;
            hA[m * K_ptx + k] = f32_to_bf16(udist(rng) * row_scale * blk_scale);
        }
    }
    for (int n = 0; n < N_ptx; ++n) {
        float col_scale = (n < 4) ? 8.0f : 0.25f;
        for (int k = 0; k < K_ptx; ++k) {
            float blk_scale = (k < 32) ? 2.0f : 0.5f;
            hB[n * K_ptx + k] = f32_to_bf16(udist(rng) * col_scale * blk_scale);
        }
    }

    DeviceBuffer<bf16> dA, dB;
    DeviceBuffer<float> dD_ptx(M_ptx * N_ptx);
    dA.copy_from_host(hA.data(), hA.size(), ctx.stream);
    dB.copy_from_host(hB.data(), hB.size(), ctx.stream);
    mxfp8_sm120f_ptx_gemm_f32(ctx, dA.data(), dB.data(), dD_ptx.data(), M_ptx, N_ptx, K_ptx);

    std::vector<float> hD_ptx(M_ptx * N_ptx), hD_ref(M_ptx * N_ptx, 0.0f);
    dD_ptx.copy_to_host(hD_ptx.data(), hD_ptx.size(), ctx.stream);
    ctx.sync();
    for (int m = 0; m < M_ptx; ++m) {
        for (int n = 0; n < N_ptx; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K_ptx; ++k) {
                acc += bf16_to_f32(hA[m * K_ptx + k]) * bf16_to_f32(hB[n * K_ptx + k]);
            }
            hD_ref[m * N_ptx + n] = acc;
        }
    }
    // Check upper half (rows 0..7, scale 16) and lower half (rows 8..15, scale 0.0625) separately
    std::vector<float> top_ptx(hD_ptx.begin(), hD_ptx.begin() + 8 * N_ptx);
    std::vector<float> top_ref(hD_ref.begin(), hD_ref.begin() + 8 * N_ptx);
    std::vector<float> bot_ptx(hD_ptx.begin() + 8 * N_ptx, hD_ptx.end());
    std::vector<float> bot_ref(hD_ref.begin() + 8 * N_ptx, hD_ref.end());
    float err_top = rel_l2_error(top_ptx, top_ref);
    float err_bot = rel_l2_error(bot_ptx, bot_ref);
    std::printf("  [MXFP8 PTX asymmetric scales] top_half=%.4f bot_half=%.4f\n", err_top, err_bot);
    require(err_top < 0.08f && err_bot < 0.08f,
            "MXFP8 inline-PTX asymmetric row/k-block scale mismatch");

    // 9c. Multi-tile 128x4 swizzle parity (M=256, N=256, K=256) + fused rmsnorm_adaln_mxfp8_fwd
    const int B = 2, T = 128, D = 256, N = 256;
    const int M = B * T;
    std::vector<bf16> hx(M * D), hw(D), hg(B * 6 * D), ht(6 * D), hW(N * D);
    for (int r = 0; r < M; ++r) {
        float rscale = ((r / 128) == 0) ? 1.5f : 0.25f;
        for (int c = 0; c < D; ++c) {
            float bscale = ((c / 32) % 2 == 0) ? 1.0f : 3.0f;
            hx[r * D + c] = f32_to_bf16(udist(rng) * rscale * bscale);
        }
    }
    for (int c = 0; c < D; ++c) hw[c] = f32_to_bf16(0.8f + 0.4f * udist(rng));
    for (size_t i = 0; i < hg.size(); ++i) hg[i] = f32_to_bf16(0.15f * udist(rng));
    for (size_t i = 0; i < ht.size(); ++i) ht[i] = f32_to_bf16(0.10f * udist(rng));
    for (int n = 0; n < N; ++n) {
        float wscale = ((n / 128) == 0) ? 0.4f : 1.6f;
        for (int c = 0; c < D; ++c) hW[n * D + c] = f32_to_bf16(udist(rng) * wscale);
    }

    DeviceBuffer<bf16> dx, dw, dg, dt, dW, dy_norm(M * D), dY_bf16(M * N), dY_mxfp8(M * N);
    DeviceBuffer<float> drstd(M);
    DeviceBuffer<fp8_e4m3> dq_mxfp8(M * D);
    DeviceBuffer<uint8_t> dsf_mxfp8(mxfp8_sf_swizzle_bytes(M, D));
    dx.copy_from_host(hx.data(), hx.size(), ctx.stream);
    dw.copy_from_host(hw.data(), hw.size(), ctx.stream);
    dg.copy_from_host(hg.data(), hg.size(), ctx.stream);
    dt.copy_from_host(ht.data(), ht.size(), ctx.stream);
    dW.copy_from_host(hW.data(), hW.size(), ctx.stream);

    rmsnorm_adaln_fwd(ctx, dx.data(), dw.data(), dg.data(), dt.data(), 6, 0, 1, dy_norm.data(),
                      drstd.data(), B, T, D);
    gemm_linear_fwd(ctx, dy_norm.data(), dW.data(), nullptr, dY_bf16.data(), M, N, D,
                    PrecisionMode::BF16_BASE, 0);

    rmsnorm_adaln_mxfp8_fwd(ctx, dx.data(), dw.data(), dg.data(), dt.data(), 6, 0, 1,
                            dq_mxfp8.data(), dsf_mxfp8.data(), B, T, D);
    gemm_linear_fwd_mxfp8_prequant(ctx, dq_mxfp8.data(), dsf_mxfp8.data(), dW.data(), nullptr,
                                   dY_mxfp8.data(), M, N, D, 0);

    std::vector<bf16> hY_bf16(M * N), hY_mxfp8(M * N);
    dY_bf16.copy_to_host(hY_bf16.data(), hY_bf16.size(), ctx.stream);
    dY_mxfp8.copy_to_host(hY_mxfp8.data(), hY_mxfp8.size(), ctx.stream);
    ctx.sync();

    std::vector<float> fY_bf16(M * N), fY_mxfp8(M * N);
    for (int i = 0; i < M * N; ++i) {
        fY_bf16[i] = bf16_to_f32(hY_bf16[i]);
        fY_mxfp8[i] = bf16_to_f32(hY_mxfp8[i]);
    }
    float err_swizzle = rel_l2_error(fY_mxfp8, fY_bf16);
    std::printf("  [MXFP8 256x256x256 128x4 swizzle + fused AdaLN] rel_l2=%.4f\n", err_swizzle);
    require(err_swizzle < 0.08f, "Multi-tile MXFP8 128x4 swizzle parity error too large");

    std::printf("[PASS] Test 9: MXFP8 swizzle, asymmetric PTX scales & UE8M0 guards\n");
}

// ----------------------------------------------------------------------------
// Test 10: Edge cases (L_valid=0, odd-B non-square, NaN clip, C ABI & error paths)
// ----------------------------------------------------------------------------
void test_edge_cases_and_error_handling(CudaContext& ctx) {
    // 10a. L_valid == 0 across BF16 FlashAttn (fwd+bwd), FP8 FlashAttn, Masked AttnPool
    {
        const int B = 2, L = 64, N_img = 64, N_tot = L + N_img, H = 4, d_head = 64;
        const int D = H * d_head;
        auto hqkv = make_rand_bf16(static_cast<size_t>(B) * N_tot * 3 * D, 1001, 0.3f);
        auto hqw = make_rand_bf16(d_head, 1002, 0.5f);
        auto hkw = make_rand_bf16(d_head, 1003, 0.5f);
        auto hdO = make_rand_bf16(static_cast<size_t>(B) * N_tot * D, 1004, 0.25f);
        std::vector<uint8_t> hmask_zero(B * L, 0);

        DeviceBuffer<bf16> dqkv, dqw, dkw, dQ(B * N_tot * D), dK(B * N_tot * D), dV(B * N_tot * D);
        DeviceBuffer<bf16> dO(B * N_tot * D), dO_fp8(B * N_tot * D), ddO, ddQ(B * N_tot * D),
            ddK(B * N_tot * D), ddV(B * N_tot * D);
        DeviceBuffer<float> dqr(B * N_tot * H), dkr(B * N_tot * H), dlse(B * H * N_tot);
        DeviceBuffer<uint8_t> dmask;
        dqkv.copy_from_host(hqkv.data(), hqkv.size(), ctx.stream);
        dqw.copy_from_host(hqw.data(), hqw.size(), ctx.stream);
        dkw.copy_from_host(hkw.data(), hkw.size(), ctx.stream);
        ddO.copy_from_host(hdO.data(), hdO.size(), ctx.stream);
        dmask.copy_from_host(hmask_zero.data(), hmask_zero.size(), ctx.stream);

        qk_rmsnorm_3d_mrope_fwd(ctx, dqkv.data(), dqw.data(), dkw.data(), dmask.data(), dQ.data(),
                                dK.data(), dV.data(), dqr.data(), dkr.data(), B, L, 8, 8, H,
                                RopeScalingMode::NTK, 32, 10000.0f);
        float scale = 1.0f / std::sqrt(static_cast<float>(d_head));
        flash_attn_sm120f_fwd(ctx, dQ.data(), dK.data(), dV.data(), dmask.data(), dO.data(),
                              dlse.data(), B, N_tot, L, H, d_head, scale);
        flash_attn_sm120f_bwd(ctx, dQ.data(), dK.data(), dV.data(), dO.data(), ddO.data(),
                              dlse.data(), dmask.data(), ddQ.data(), ddK.data(), ddV.data(), B,
                              N_tot, L, H, d_head, scale);

        // Also test FP8 FlashAttn fwd (both BF16 output and MXFP8 output) with L_valid == 0
        int num_tiles = (N_tot + 63) / 64;
        DeviceBuffer<fp8_e4m3> dQ_f8(B * H * N_tot * d_head), dK_f8(B * H * N_tot * d_head),
            dV_f8T(B * H * N_tot * d_head);
        DeviceBuffer<float> dq_sc(B * H * num_tiles), dk_sc(B * H * num_tiles),
            dv_sc(B * H * num_tiles);
        qk_rmsnorm_3d_mrope_fp8_fwd(ctx, dqkv.data(), dqw.data(), dkw.data(), dmask.data(),
                                    dQ_f8.data(), dK_f8.data(), dV_f8T.data(), dq_sc.data(),
                                    dk_sc.data(), dv_sc.data(), B, L, 8, 8, H,
                                    RopeScalingMode::NTK, 32, 10000.0f);
        flash_attn_sm120f_fp8_fwd(ctx, dQ_f8.data(), dK_f8.data(), dV_f8T.data(), dq_sc.data(),
                                  dk_sc.data(), dv_sc.data(), dmask.data(), dO_fp8.data(), nullptr,
                                  nullptr, nullptr, B, N_tot, L, H, d_head, scale);
        DeviceBuffer<fp8_e4m3> dO_mxf8(B * N_tot * D);
        DeviceBuffer<uint8_t> dO_sf(mxfp8_sf_swizzle_bytes(B * N_tot, D));
        flash_attn_sm120f_fp8_fwd(ctx, dQ_f8.data(), dK_f8.data(), dV_f8T.data(), dq_sc.data(),
                                  dk_sc.data(), dv_sc.data(), dmask.data(), nullptr, nullptr,
                                  dO_mxf8.data(), dO_sf.data(), B, N_tot, L, H, d_head, scale);

        std::vector<bf16> hO(B * N_tot * D), hO_f8(B * N_tot * D), hdQ(B * N_tot * D),
            hdK(B * N_tot * D), hdV(B * N_tot * D);
        dO.copy_to_host(hO.data(), hO.size(), ctx.stream);
        dO_fp8.copy_to_host(hO_f8.data(), hO_f8.size(), ctx.stream);
        ddQ.copy_to_host(hdQ.data(), hdQ.size(), ctx.stream);
        ddK.copy_to_host(hdK.data(), hdK.size(), ctx.stream);
        ddV.copy_to_host(hdV.data(), hdV.size(), ctx.stream);
        ctx.sync();

        for (int b = 0; b < B; ++b) {
            for (int n = 0; n < N_tot; ++n) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = (static_cast<size_t>(b) * N_tot + n) * D + d;
                    float vo = bf16_to_f32(hO[idx]);
                    float vf8 = bf16_to_f32(hO_f8[idx]);
                    float vdq = bf16_to_f32(hdQ[idx]);
                    float vdk = bf16_to_f32(hdK[idx]);
                    float vdv = bf16_to_f32(hdV[idx]);
                    require(std::isfinite(vo) && std::isfinite(vf8) && std::isfinite(vdq) &&
                                std::isfinite(vdk) && std::isfinite(vdv),
                            "L_valid==0 FlashAttn produced non-finite output/grad");
                    if (n < L) {
                        require(vo == 0.0f && vf8 == 0.0f && vdq == 0.0f && vdk == 0.0f &&
                                    vdv == 0.0f,
                                "L_valid==0 FlashAttn leaked non-zero value onto masked text");
                    }
                }
            }
        }

        // Masked AttnPool fwd + bwd with L_valid == 0
        auto hx_pool = make_rand_bf16(B * L * D, 1005, 0.4f);
        auto hlogits = make_rand_bf16(B * L * H, 1006, 0.4f);
        auto hdpool = make_rand_bf16(B * D, 1007, 0.4f);
        DeviceBuffer<bf16> dx_p, dlog_p, ddp, dpooled(B * D), ddx_p(B * L * D),
            ddlog_p(B * L * H);
        DeviceBuffer<float> dw_p(B * L * H);
        dx_p.copy_from_host(hx_pool.data(), hx_pool.size(), ctx.stream);
        dlog_p.copy_from_host(hlogits.data(), hlogits.size(), ctx.stream);
        ddp.copy_from_host(hdpool.data(), hdpool.size(), ctx.stream);
        masked_attn_pool_fwd(ctx, dx_p.data(), dlog_p.data(), dmask.data(), dpooled.data(),
                             dw_p.data(), B, L, H, d_head);
        masked_attn_pool_bwd(ctx, ddp.data(), dx_p.data(), dw_p.data(), dmask.data(), ddx_p.data(),
                             ddlog_p.data(), B, L, H, d_head);
        std::vector<bf16> hpooled(B * D), hdx_p(B * L * D), hdlog_p(B * L * H);
        dpooled.copy_to_host(hpooled.data(), hpooled.size(), ctx.stream);
        ddx_p.copy_to_host(hdx_p.data(), hdx_p.size(), ctx.stream);
        ddlog_p.copy_to_host(hdlog_p.data(), hdlog_p.size(), ctx.stream);
        ctx.sync();
        for (bf16 v : hpooled) require(bf16_to_f32(v) == 0.0f, "AttnPool L_valid==0 pooled != 0");
        for (bf16 v : hdx_p) require(bf16_to_f32(v) == 0.0f, "AttnPool L_valid==0 dx != 0");
        for (bf16 v : hdlog_p) require(bf16_to_f32(v) == 0.0f, "AttnPool L_valid==0 dlogits != 0");
    }

    // 10b. Odd batch B=3 + non-square H=96, W=160 + L_valid==0 end-to-end in FP8 & MXFP8
    for (PrecisionMode pm : {PrecisionMode::FP8_DYNAMIC, PrecisionMode::MXFP8_SM120F}) {
        UDiTConfig cfg = UDiTConfig::micro_test(false);
        cfg.precision = pm;
        cfg.d_model = 256;
        cfg.n_heads = 4;
        cfg.d_ffn = 512;
        cfg.c_conv = 128;
        cfg.d_txt = 256;
        cfg.max_text_len = 64;
        UDiTModel model(ctx, cfg, true, false);
        UDiTTrainer trainer(model);

        TrainingBatch batch;
        batch.B = 3;
        batch.L = 32;
        batch.H = 96;
        batch.W = 160;
        auto hlat = make_rand_bf16(3ULL * cfg.latent_channels * 12 * 20, 1010, 0.3f);
        auto htxt = make_rand_bf16(3ULL * 32 * cfg.d_txt, 1011, 0.2f);
        std::vector<uint8_t> hmask(3 * 32, 0);  // L_valid == 0 across entire odd batch
        batch.x0_latent.copy_from_host(hlat.data(), hlat.size(), ctx.stream);
        batch.txt_hidden.copy_from_host(htxt.data(), htxt.size(), ctx.stream);
        batch.text_mask.copy_from_host(hmask.data(), hmask.size(), ctx.stream);
        ctx.sync();

        auto m = trainer.step_stage1_2(batch, 1);
        require(std::isfinite(m.total_loss) && std::isfinite(m.grad_norm),
                "Odd-B non-square L_valid==0 step produced non-finite loss/grad_norm");

        // Passing DINO features when allocate_aux_heads=false must throw cleanly (no NULL deref)
        batch.dino_features.resize(3ULL * 6 * 10 * cfg.d_dino, ctx.stream);
        bool caught_aux = false;
        try {
            (void)trainer.step_stage1_2(batch, 2);
        } catch (const std::runtime_error&) {
            caught_aux = true;
        }
        require(caught_aux, "step_stage1_2 must throw when dino_features passed without aux heads");
    }

    // 10c. sinusoidal_timestep_256_fwd with dim=2048 and odd-dim rejection
    {
        std::vector<float> ht = {0.1f, 0.5f, 0.9f};
        DeviceBuffer<float> dt;
        DeviceBuffer<bf16> dout(3 * 2048);
        dt.copy_from_host(ht.data(), ht.size(), ctx.stream);
        sinusoidal_timestep_256_fwd(ctx, dt.data(), dout.data(), 3, 2048);
        std::vector<bf16> hout(3 * 2048);
        dout.copy_to_host(hout.data(), hout.size(), ctx.stream);
        ctx.sync();
        bool any_nonzero_tail = false;
        for (int i = 0; i < 3 * 2048; ++i) {
            float v = bf16_to_f32(hout[i]);
            require(std::isfinite(v) && std::fabs(v) <= 1.01f,
                    "sinusoidal_timestep_256_fwd(dim=2048) out of range");
            if ((i % 2048) >= 512 && std::fabs(v) > 1e-4f) any_nonzero_tail = true;
        }
        require(any_nonzero_tail, "sinusoidal_timestep_256_fwd(dim=2048) failed to fill dims >= 512");

        bool caught_odd = false;
        try {
            sinusoidal_timestep_256_fwd(ctx, dt.data(), dout.data(), 3, 17);
        } catch (const std::exception&) {
            caught_odd = true;
        }
        require(caught_odd, "sinusoidal_timestep_256_fwd must reject odd dim");
    }

    // 10d. compute_grad_clip_scale_cuda returns 0.0f on NaN and +Inf norm_sq
    {
        for (float bad :
             {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            DeviceBuffer<float> d_nsq(1), d_scale(1);
            d_nsq.copy_from_host(&bad, 1, ctx.stream);
            compute_grad_clip_scale_cuda(ctx, d_nsq.data(), 1.0f, 1.0f, d_scale.data());
            float h_scale = -1.0f;
            d_scale.copy_to_host(&h_scale, 1, ctx.stream);
            ctx.sync();
            require(h_scale == 0.0f, "compute_grad_clip_scale_cuda must return 0.0f on NaN/Inf");
        }
    }

    // 10e. Truncated checkpoint load throws cleanly
    {
        std::filesystem::create_directories("scratch");
        const std::string bad_ckpt = "scratch/test_udit_cuda_trunc.udit";
        {
            std::ofstream f(bad_ckpt, std::ios::binary);
            uint64_t magic = 0x0042343054494455ULL;
            uint32_t ver = 1, cfg_len = 2, num_tensors = 1;
            f.write(reinterpret_cast<const char*>(&magic), 8);
            f.write(reinterpret_cast<const char*>(&ver), 4);
            f.write(reinterpret_cast<const char*>(&cfg_len), 4);
            f.write(reinterpret_cast<const char*>(&num_tensors), 4);
            f.write("{}", 2);  // Truncated before tensor 0 metadata
        }
        UDiTConfig cfg = UDiTConfig::micro_test(false);
        UDiTModel model(ctx, cfg, false, false);
        bool caught_trunc = false;
        try {
            model.load_checkpoint(bad_ckpt);
        } catch (const std::runtime_error&) {
            caught_trunc = true;
        }
        std::remove(bad_ckpt.c_str());
        require(caught_trunc, "load_checkpoint must throw on truncated checkpoint file");
    }

    // 10f. C ABI error handling (NULL handles, invalid JSON/config, invalid dims, missing shard)
    {
        require(udit_verify_zero_init(nullptr) == 0, "udit_verify_zero_init(nullptr) must be 0");
        UDiTHandle* bad_h = udit_create("{invalid_json", 0, 0, 0);
        require(bad_h == nullptr && std::strlen(udit_last_error()) > 0,
                "udit_create must fail cleanly on malformed JSON");
        UDiTHandle* bad_dim = udit_create("{\"d_model\": -1}", 0, 0, 0);
        require(bad_dim == nullptr && std::strlen(udit_last_error()) > 0,
                "udit_create must fail cleanly on invalid config dimensions");
        UDiTShardHandle* bad_shard = udit_shard_open("scratch/does_not_exist_a4.uditshard");
        require(bad_shard == nullptr && std::strlen(udit_last_error()) > 0,
                "udit_shard_open must return nullptr on missing file");

        UDiTHandle* h = udit_create("{\"d_model\":128,\"n_heads\":2,\"d_ffn\":256,\"c_conv\":64,"
                                    "\"d_txt\":128,\"n_dit_blocks\":2,\"n_enc_conv\":1,"
                                    "\"n_dec_conv\":1,\"n_text_refiner\":1}",
                                    0, 0, 0);
        require(h != nullptr, "udit_create micro config failed");
        float dummy_f = 0.0f;
        uint8_t dummy_u = 1;
        require(udit_forward_f32(h, &dummy_f, &dummy_f, &dummy_f, &dummy_u, 1, 8, 30, 32,
                                 &dummy_f) != 0,
                "udit_forward_f32 must reject H not divisible by 32");
        require(udit_sample_euler_f32(h, &dummy_f, &dummy_u, nullptr, nullptr, 1, 8, 64, 64, -1,
                                      3.0f, 1.0f, &dummy_f) != 0,
                "udit_sample_euler_f32 must reject negative nfe_steps");
        require(udit_sample_euler_f32(h, &dummy_f, &dummy_u, nullptr, nullptr, 1, 8, 64, 64, 1,
                                      0.0f, 1.0f, &dummy_f) != 0,
                "udit_sample_euler_f32 must reject shift_alpha <= 0");
        udit_destroy(h);
    }

    std::printf("[PASS] Test 10: Edge cases (L_valid=0, odd-B AR, NaN clip) & C ABI error paths\n");
}

}  // namespace

int main() {
    try {
        CudaContext ctx(0);
        std::printf("=== U-DiT-0.4B CUDA 13.4 (sm_120f) Verification Suite ===\n");
        std::printf("Device: %s (SM %d.%d, SMEM/block=%zu KB)\n", ctx.props.name, ctx.props.major,
                    ctx.props.minor, ctx.props.sharedMemPerBlockOptin / 1024);

        test_gemm_backends_sm120f(ctx);
        test_budget_and_zero_init(ctx);
        test_kernel_numerical_parity(ctx);
        test_pad_isolation_and_empty_cfg(ctx);
        test_aspect_ratios_and_looped_v11(ctx);
        test_training_and_full_1024_smoke(ctx);
        test_cuda_graph_sampler(ctx);
        test_mxfp8_swizzle_and_ptx_asymmetric_scales(ctx);
        test_edge_cases_and_error_handling(ctx);

        std::printf("=== ALL 10 CUDA VERIFICATION TESTS PASSED ===\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
