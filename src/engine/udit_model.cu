/**
 * @file udit_model.cu
 * @brief Complete U-DiT-0.4B (Single-Stream) model implementation:
 *        exact 390.2M parameter registry, zero-init enforcement, forward & backward passes
 *        with optional DiT & ConvNeXt gradient checkpointing and Looped-DiT v1.1,
 *        stream-ordered persistent workspaces, fused 3D-mRoPE cache & residual+norm,
 *        zero-sync multi-tensor Muon+AdamW+async-CPU-EMA stepping, and binary .udit I/O.
 */

#include "udit_model.h"
#include "udit_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace udit {

namespace {

__global__ void broadcast_add_row_bf16_kernel(const bf16* __restrict__ x,
                                              const bf16* __restrict__ row, bf16* __restrict__ out,
                                              int B, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    out[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(row[d]));
}

__global__ void reduce_rows_add_bf16_kernel(const bf16* __restrict__ dx, bf16* __restrict__ drow,
                                            int B, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int b = 0; b < B; ++b) {
        acc += __bfloat162float(dx[static_cast<size_t>(b) * D + d]);
    }
    drow[d] = __float2bfloat16(__bfloat162float(drow[d]) + acc);
}

__global__ void mean_pool_visual_tokens_fwd_kernel(const bf16* __restrict__ z,
                                                   bf16* __restrict__ out, int B, int L, int N_img,
                                                   int D) {
    int b = blockIdx.x;
    int d = threadIdx.x + blockIdx.y * blockDim.x;
    if (b >= B || d >= D) return;
    int N_tot = L + N_img;
    float acc = 0.0f;
    for (int n = 0; n < N_img; ++n) {
        acc += __bfloat162float(z[(static_cast<size_t>(b) * N_tot + L + n) * D + d]);
    }
    out[static_cast<size_t>(b) * D + d] = __float2bfloat16(acc / static_cast<float>(N_img));
}

__global__ void mean_pool_visual_tokens_bwd_add_kernel(const bf16* __restrict__ dout,
                                                       bf16* __restrict__ dz, int B, int L,
                                                       int N_img, int D) {
    int N_tot = L + N_img;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N_img * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t bn = idx / D;
    int n = static_cast<int>(bn % N_img);
    int b = static_cast<int>(bn / N_img);
    float g = __bfloat162float(dout[static_cast<size_t>(b) * D + d]) / static_cast<float>(N_img);
    size_t z_off = (static_cast<size_t>(b) * N_tot + L + n) * D + d;
    dz[z_off] = __float2bfloat16(__bfloat162float(dz[z_off]) + g);
}

inline float host_bf16_bits_to_f32(uint16_t raw) {
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

}  // namespace

UDiTModel::UDiTModel(CudaContext& ctx, const UDiTConfig& cfg, bool allocate_training_state,
                     bool allocate_aux_heads)
    : ctx_(ctx),
      cfg_(cfg),
      has_train_state_(allocate_training_state),
      has_aux_heads_(allocate_aux_heads),
      use_weight_cache_(!allocate_training_state) {
    cfg_.validate();

    const int D = cfg_.d_model;
    const int C = cfg_.c_conv;
    const int C_mid = C * cfg_.conv_expansion;
    const int C_patch = 4 * cfg_.latent_channels;  // 128 for FLUX.2 32ch
    const int H = cfg_.n_heads;

    // ------------------------------------------------------------------------
    // 1. Conditioning (AdaLN-Single)
    // ------------------------------------------------------------------------
    time_fc1_w_ = add_param("cond.time_mlp.fc1.weight", ModuleGroup::CONDITIONING,
                            OptimGroup::ADAMW, {D, cfg_.time_sin_dim}, true, false);
    time_fc1_b_ = add_param("cond.time_mlp.fc1.bias", ModuleGroup::CONDITIONING, OptimGroup::ADAMW,
                            {D}, false, true);
    time_fc2_w_ = add_param("cond.time_mlp.fc2.weight", ModuleGroup::CONDITIONING,
                            OptimGroup::ADAMW, {D, D}, true, false);
    time_fc2_b_ = add_param("cond.time_mlp.fc2.bias", ModuleGroup::CONDITIONING, OptimGroup::ADAMW,
                            {D}, false, true);
    pool_fc_w_ = add_param("cond.pool_mlp.fc.weight", ModuleGroup::CONDITIONING, OptimGroup::ADAMW,
                           {D, D}, true, false);
    pool_fc_b_ = add_param("cond.pool_mlp.fc.bias", ModuleGroup::CONDITIONING, OptimGroup::ADAMW,
                           {D}, false, true);
    adaln_dit_w_ = add_param("cond.adaln_dit.weight", ModuleGroup::CONDITIONING, OptimGroup::ADAMW,
                             {6 * D, D}, true, false);
    adaln_conv_w_ = add_param("cond.adaln_conv.weight", ModuleGroup::CONDITIONING,
                              OptimGroup::ADAMW, {3 * C, D}, true, false);
    if (cfg_.looped_dit_v11) {
        iter_emb_ = add_param("cond.iter_emb", ModuleGroup::CONDITIONING, OptimGroup::ADAMW, {2, D},
                              false, true);
    }

    // ------------------------------------------------------------------------
    // 2. Text Projector + Masked Attention Pooler + Text Refiner (2 blocks)
    // ------------------------------------------------------------------------
    txt_proj_norm_ = add_param("text.proj.norm", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                               {cfg_.d_txt}, false, false);
    txt_proj_w_ = add_param("text.proj.weight", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                            {D, cfg_.d_txt}, true, false);
    txt_proj_b_ =
        add_param("text.proj.bias", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW, {D}, false, true);
    txt_pool_norm_ =
        add_param("text.pool.norm", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW, {D}, false, false);
    txt_pool_score_w_ = add_param("text.pool.score.weight", ModuleGroup::TEXT_BRANCH,
                                  OptimGroup::ADAMW, {H, D}, true, false);
    txt_pool_out_w_ = add_param("text.pool.out.weight", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                                {D, D}, true, false);
    txt_pool_out_b_ = add_param("text.pool.out.bias", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                                {D}, false, true);

    text_refiner_.resize(cfg_.n_text_refiner);
    for (int i = 0; i < cfg_.n_text_refiner; ++i) {
        std::string pfx = "text.refiner." + std::to_string(i) + ".";
        auto& blk = text_refiner_[i];
        blk.norm1_w = add_param(pfx + "norm1", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW, {D},
                                false, false);
        blk.norm2_w = add_param(pfx + "norm2", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW, {D},
                                false, false);
        blk.adaln_tbl = add_param(pfx + "adaln_tbl", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                                  {6, D}, false, true);
        blk.w_qkv = add_param(pfx + "attn.w_qkv", ModuleGroup::TEXT_BRANCH, OptimGroup::MUON_2D,
                              {3 * D, D}, true, false, 3, D, D);
        blk.w_o = add_param(pfx + "attn.w_o", ModuleGroup::TEXT_BRANCH, OptimGroup::MUON_2D, {D, D},
                            true, false, 1, D, D);
        blk.q_norm_w = add_param(pfx + "attn.q_norm", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                                 {D}, false, false);
        blk.k_norm_w = add_param(pfx + "attn.k_norm", ModuleGroup::TEXT_BRANCH, OptimGroup::ADAMW,
                                 {D}, false, false);
        blk.w_gate_up = add_param(pfx + "ffn.w_gate_up", ModuleGroup::TEXT_BRANCH,
                                  OptimGroup::MUON_2D, {2 * cfg_.d_ffn, D}, true, false, 2,
                                  cfg_.d_ffn, D);
        blk.w_down = add_param(pfx + "ffn.w_down", ModuleGroup::TEXT_BRANCH, OptimGroup::MUON_2D,
                               {D, cfg_.d_ffn}, true, false, 1, D, cfg_.d_ffn);
    }

    // ------------------------------------------------------------------------
    // 3. Input Stem + Output Head
    // ------------------------------------------------------------------------
    stem_conv_w_ = add_param("stem.conv.weight", ModuleGroup::STEM_AND_OUT, OptimGroup::ADAMW,
                             {C, C_patch * 9}, true, false);
    stem_conv_b_ = add_param("stem.conv.bias", ModuleGroup::STEM_AND_OUT, OptimGroup::ADAMW, {C},
                             false, true);
    out_norm_w_ = add_param("out.norm", ModuleGroup::STEM_AND_OUT, OptimGroup::ADAMW, {C}, false,
                            false);
    out_adaln_tbl_ = add_param("out.adaln_tbl", ModuleGroup::STEM_AND_OUT, OptimGroup::ADAMW,
                               {2, C}, false, true);
    // RFC Invariant #2: final Conv3x3(512, 128) strictly zero-initialized
    out_conv_w_ = add_param("out.conv.weight", ModuleGroup::STEM_AND_OUT, OptimGroup::ADAMW,
                            {C_patch, C * 9}, true, true);
    out_conv_b_ = add_param("out.conv.bias", ModuleGroup::STEM_AND_OUT, OptimGroup::ADAMW,
                            {C_patch}, false, true);

    // ------------------------------------------------------------------------
    // 4. Downsample + Upsample + Skip Fusion
    // ------------------------------------------------------------------------
    down_conv_w_ = add_param("down.conv.weight", ModuleGroup::DOWN_UP_SKIP, OptimGroup::ADAMW,
                             {D, 4 * C}, true, false);
    down_conv_b_ = add_param("down.conv.bias", ModuleGroup::DOWN_UP_SKIP, OptimGroup::ADAMW, {D},
                             false, true);
    up_conv_w_ = add_param("up.conv.weight", ModuleGroup::DOWN_UP_SKIP, OptimGroup::MUON_2D,
                           {4 * C, D}, true, false, 1, 4 * C, D);
    up_conv_b_ = add_param("up.conv.bias", ModuleGroup::DOWN_UP_SKIP, OptimGroup::ADAMW, {4 * C},
                           false, true);
    skip_norm_w_ = add_param("skip.norm", ModuleGroup::DOWN_UP_SKIP, OptimGroup::ADAMW, {2 * C},
                             false, false);
    skip_conv_w_ = add_param("skip.conv.weight", ModuleGroup::DOWN_UP_SKIP, OptimGroup::MUON_2D,
                             {C, 2 * C}, true, false, 1, C, 2 * C);
    skip_conv_b_ = add_param("skip.conv.bias", ModuleGroup::DOWN_UP_SKIP, OptimGroup::ADAMW, {C},
                             false, true);

    // ------------------------------------------------------------------------
    // 5. Encoder & Decoder ConvNeXt (8 + 8 = 16 blocks)
    // ------------------------------------------------------------------------
    auto register_convnext = [&](std::vector<ConvNeXtBlockParams>& vec, int count,
                                 const std::string& prefix) {
        vec.resize(count);
        for (int i = 0; i < count; ++i) {
            std::string pfx = prefix + "." + std::to_string(i) + ".";
            auto& blk = vec[i];
            blk.dw_w = add_param(pfx + "dw.weight", ModuleGroup::CONVNEXT_ENC_DEC,
                                 OptimGroup::ADAMW, {C, 49}, true, false);
            blk.norm_w = add_param(pfx + "norm", ModuleGroup::CONVNEXT_ENC_DEC, OptimGroup::ADAMW,
                                   {C}, false, false);
            blk.adaln_tbl = add_param(pfx + "adaln_tbl", ModuleGroup::CONVNEXT_ENC_DEC,
                                      OptimGroup::ADAMW, {3, C}, false, true);
            blk.pw1_w = add_param(pfx + "pw1.weight", ModuleGroup::CONVNEXT_ENC_DEC,
                                  OptimGroup::MUON_2D, {C_mid, C}, true, false, 1, C_mid, C);
            blk.pw1_b = add_param(pfx + "pw1.bias", ModuleGroup::CONVNEXT_ENC_DEC,
                                  OptimGroup::ADAMW, {C_mid}, false, true);
            blk.pw2_w = add_param(pfx + "pw2.weight", ModuleGroup::CONVNEXT_ENC_DEC,
                                  OptimGroup::MUON_2D, {C, C_mid}, true, false, 1, C, C_mid);
            blk.pw2_b = add_param(pfx + "pw2.bias", ModuleGroup::CONVNEXT_ENC_DEC,
                                  OptimGroup::ADAMW, {C}, false, true);
        }
    };
    register_convnext(enc_conv_, cfg_.n_enc_conv, "enc_conv");
    register_convnext(dec_conv_, cfg_.n_dec_conv, "dec_conv");

    // ------------------------------------------------------------------------
    // 6. Core Single-Stream DiT (26 blocks) + 13 U-Skip gates
    // ------------------------------------------------------------------------
    dit_blocks_.resize(cfg_.n_dit_blocks);
    for (int i = 0; i < cfg_.n_dit_blocks; ++i) {
        std::string pfx = "dit.blocks." + std::to_string(i) + ".";
        auto& blk = dit_blocks_[i];
        blk.norm1_w =
            add_param(pfx + "norm1", ModuleGroup::CORE_DIT, OptimGroup::ADAMW, {D}, false, false);
        blk.norm2_w =
            add_param(pfx + "norm2", ModuleGroup::CORE_DIT, OptimGroup::ADAMW, {D}, false, false);
        blk.adaln_tbl = add_param(pfx + "adaln_tbl", ModuleGroup::CORE_DIT, OptimGroup::ADAMW,
                                  {6, D}, false, true);
        blk.w_qkv = add_param(pfx + "attn.w_qkv", ModuleGroup::CORE_DIT, OptimGroup::MUON_2D,
                              {3 * D, D}, true, false, 3, D, D);
        blk.w_o = add_param(pfx + "attn.w_o", ModuleGroup::CORE_DIT, OptimGroup::MUON_2D, {D, D},
                            true, false, 1, D, D);
        blk.q_norm_w = add_param(pfx + "attn.q_norm", ModuleGroup::CORE_DIT, OptimGroup::ADAMW, {D},
                                 false, false);
        blk.k_norm_w = add_param(pfx + "attn.k_norm", ModuleGroup::CORE_DIT, OptimGroup::ADAMW, {D},
                                 false, false);
        blk.w_gate_up = add_param(pfx + "ffn.w_gate_up", ModuleGroup::CORE_DIT, OptimGroup::MUON_2D,
                                  {2 * cfg_.d_ffn, D}, true, false, 2, cfg_.d_ffn, D);
        blk.w_down = add_param(pfx + "ffn.w_down", ModuleGroup::CORE_DIT, OptimGroup::MUON_2D,
                               {D, cfg_.d_ffn}, true, false, 1, D, cfg_.d_ffn);
    }

    int half = cfg_.n_dit_blocks / 2;
    uskip_gates_.resize(half);
    for (int i = 0; i < half; ++i) {
        uskip_gates_[i] = add_param("dit.uskip." + std::to_string(i) + ".gate",
                                    ModuleGroup::CORE_DIT, OptimGroup::ADAMW, {D}, false, true);
    }

    // ------------------------------------------------------------------------
    // 7. Auxiliary Training-Only Heads (excluded from 0.4B inference backbone)
    // ------------------------------------------------------------------------
    if (has_aux_heads_) {
        aux_.repa_up_w = add_param("aux.repa.up.weight", ModuleGroup::AUX_TRAIN_HEADS,
                                   OptimGroup::MUON_2D, {4 * cfg_.d_dino, D}, true, false, 1,
                                   4 * cfg_.d_dino, D);
        aux_.repa_up_b = add_param("aux.repa.up.bias", ModuleGroup::AUX_TRAIN_HEADS,
                                   OptimGroup::ADAMW, {4 * cfg_.d_dino}, false, true);
        aux_.repa_out_w = add_param("aux.repa.out.weight", ModuleGroup::AUX_TRAIN_HEADS,
                                    OptimGroup::MUON_2D, {cfg_.d_dino, cfg_.d_dino}, true, false, 1,
                                    cfg_.d_dino, cfg_.d_dino);
        aux_.repa_out_b = add_param("aux.repa.out.bias", ModuleGroup::AUX_TRAIN_HEADS,
                                    OptimGroup::ADAMW, {cfg_.d_dino}, false, true);

        aux_.feat_proj0_w = add_param("aux.distill.feat0.weight", ModuleGroup::AUX_TRAIN_HEADS,
                                      OptimGroup::MUON_2D, {cfg_.d_teacher, C}, true, false, 1,
                                      cfg_.d_teacher, C);
        aux_.feat_proj0_b = add_param("aux.distill.feat0.bias", ModuleGroup::AUX_TRAIN_HEADS,
                                      OptimGroup::ADAMW, {cfg_.d_teacher}, false, true);
        aux_.feat_proj1_w = add_param("aux.distill.feat1.weight", ModuleGroup::AUX_TRAIN_HEADS,
                                      OptimGroup::MUON_2D, {cfg_.d_teacher, C}, true, false, 1,
                                      cfg_.d_teacher, C);
        aux_.feat_proj1_b = add_param("aux.distill.feat1.bias", ModuleGroup::AUX_TRAIN_HEADS,
                                      OptimGroup::ADAMW, {cfg_.d_teacher}, false, true);

        aux_.dmd2_disc_w = add_param("aux.dmd2_disc.weight", ModuleGroup::AUX_TRAIN_HEADS,
                                     OptimGroup::ADAMW, {1, D}, true, false);
        aux_.dmd2_disc_b = add_param("aux.dmd2_disc.bias", ModuleGroup::AUX_TRAIN_HEADS,
                                     OptimGroup::ADAMW, {1}, false, true);
    }

    init_parameters();

    // Default identity FLUX.2 128-channel latent normalization stats (mean=0, std=1)
    std::vector<float> h_mean(C_patch, 0.0f);
    std::vector<float> h_std(C_patch, 1.0f);
    vae_bn_mean_.copy_from_host(h_mean.data(), C_patch, ctx_.stream);
    vae_bn_std_.copy_from_host(h_std.data(), C_patch, ctx_.stream);
    ctx_.sync();
}

UDiTModel::~UDiTModel() {
    if (ema_cpu_thread_.joinable()) {
        ema_cpu_thread_.join();
    }
    ema_cpu_error_.clear();
    if (ctx_.copy_stream) {
        (void)cudaStreamSynchronize(ctx_.copy_stream);
    }
    if (ema_copy_event_) {
        cudaEventDestroy(ema_copy_event_);
        ema_copy_event_ = nullptr;
    }
    evict_weight_cache();
}

void UDiTModel::wait_cpu_ema() {
    if (ema_cpu_thread_.joinable()) {
        ema_cpu_thread_.join();
    }
    if (!ema_cpu_error_.empty()) {
        std::string err = std::move(ema_cpu_error_);
        ema_cpu_error_.clear();
        throw std::runtime_error(err);
    }
}

void UDiTModel::evict_weight_cache() const {
    for (const auto& up : params_) {
        if (up && !up->data.empty()) {
            ctx_.evict_weight_ptr(up->data.data());
        }
    }
    ++model_graph_epoch_;
}

ParamTensor* UDiTModel::add_param(const std::string& name, ModuleGroup group, OptimGroup optim,
                                  std::vector<int64_t> shape, bool apply_wd, bool zero_init,
                                  int muon_slices, int muon_rows, int muon_cols) {
    auto p = std::make_unique<ParamTensor>();
    p->name = name;
    p->group = group;
    p->optim = optim;
    p->shape = std::move(shape);
    size_t n = 1;
    for (auto d : p->shape) n *= static_cast<size_t>(d);
    p->numel = n;
    p->apply_weight_decay = apply_wd;
    p->is_zero_init = zero_init;
    p->muon_num_slices = muon_slices;
    p->muon_rows = muon_rows;
    p->muon_cols = muon_cols;

    p->data.resize(n, ctx_.stream);
    if (has_train_state_) {
        p->grad.resize(n, ctx_.stream);
        p->master.resize(n, ctx_.stream);
        if (optim == OptimGroup::MUON_2D) {
            p->muon_buf.resize(n, ctx_.stream);
            p->muon_buf.zero_async(ctx_.stream);
        } else {
            p->adam_m.resize(n, ctx_.stream);
            p->adam_v.resize(n, ctx_.stream);
            p->adam_m.zero_async(ctx_.stream);
            p->adam_v.zero_async(ctx_.stream);
        }
        if (cfg_.enable_ema && group != ModuleGroup::AUX_TRAIN_HEADS) {
            if (cfg_.ema_on_cpu) {
                p->ema_cpu.resize(n, 0.0f);
            } else {
                p->ema_gpu.resize(n, ctx_.stream);
            }
        }
    }

    ParamTensor* raw = p.get();
    params_.push_back(std::move(p));
    return raw;
}

void UDiTModel::build_static_optim_tables() {
    if (!has_train_state_) return;

    std::vector<TensorSpan> h_grad_spans;
    h_grad_spans.reserve(params_.size());

    std::vector<TensorSpan> h_ema_spans;
    if (cfg_.enable_ema && !cfg_.ema_on_cpu) {
        h_ema_spans.reserve(params_.size());
    }

    std::vector<AdamWParamDesc> h_adamw;
    h_adamw.reserve(params_.size());

    std::unordered_map<uint64_t, std::vector<MuonSliceDesc>> muon_buckets;
    std::vector<uint64_t> bucket_order;

    for (auto& up : params_) {
        ParamTensor& p = *up;
        h_grad_spans.push_back({p.grad.data(), p.grad.data(), p.numel});

        float wd = p.apply_weight_decay ? cfg_.weight_decay : 0.0f;
        if (p.optim == OptimGroup::MUON_2D) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(p.muon_rows)) << 32) |
                           static_cast<uint32_t>(p.muon_cols);
            auto it = muon_buckets.find(key);
            if (it == muon_buckets.end()) {
                bucket_order.push_back(key);
                it = muon_buckets.emplace(key, std::vector<MuonSliceDesc>{}).first;
            }
            size_t slice_elems = static_cast<size_t>(p.muon_rows) * p.muon_cols;
            for (int s = 0; s < p.muon_num_slices; ++s) {
                size_t off = static_cast<size_t>(s) * slice_elems;
                it->second.push_back({p.data.data() + off, p.master.data() + off,
                                      p.grad.data() + off, p.muon_buf.data() + off, wd});
            }
        } else {
            h_adamw.push_back({p.data.data(), p.master.data(), p.grad.data(), p.adam_m.data(),
                               p.adam_v.data(), p.numel, wd});
        }

        if (cfg_.enable_ema && !cfg_.ema_on_cpu && p.group != ModuleGroup::AUX_TRAIN_HEADS) {
            h_ema_spans.push_back({p.ema_gpu.data(), p.data.data(), p.numel});
        }
    }

    d_grad_spans_.copy_from_host(h_grad_spans.data(), h_grad_spans.size(), ctx_.stream);
    if (!h_ema_spans.empty()) {
        d_ema_spans_.copy_from_host(h_ema_spans.data(), h_ema_spans.size(), ctx_.stream);
    }
    if (!h_adamw.empty()) {
        d_adamw_descs_.copy_from_host(h_adamw.data(), h_adamw.size(), ctx_.stream);
    }

    d_muon_buckets_.clear();
    d_muon_buckets_.reserve(bucket_order.size());
    for (uint64_t key : bucket_order) {
        MuonBucketDevice b;
        b.rows = static_cast<int>(key >> 32);
        b.cols = static_cast<int>(key & 0xFFFFFFFFULL);
        const auto& slices = muon_buckets[key];
        b.num_slices = static_cast<int>(slices.size());
        b.d_slices.copy_from_host(slices.data(), slices.size(), ctx_.stream);
        d_muon_buckets_.push_back(std::move(b));
    }
}

void UDiTModel::init_parameters() {
    std::mt19937_64 rng(cfg_.seed);
    std::vector<float> h_f32;
    std::vector<bf16> h_bf16;

    const int D = cfg_.d_model;
    const int C = cfg_.c_conv;

    for (auto& up : params_) {
        ParamTensor& p = *up;
        h_f32.resize(p.numel);
        h_bf16.resize(p.numel);

        bool is_norm = (p.name.find("norm") != std::string::npos);
        if (p.is_zero_init) {
            std::fill(h_f32.begin(), h_f32.end(), 0.0f);
        } else if (is_norm) {
            std::fill(h_f32.begin(), h_f32.end(), 1.0f);
        } else {
            int64_t fan_in = (p.shape.size() >= 2) ? p.shape[1] : p.shape[0];
            float std_dev = 1.0f / std::sqrt(static_cast<float>(fan_in));
            if (p.name.find("w_o") != std::string::npos ||
                p.name.find("w_down") != std::string::npos ||
                p.name.find("pw2.weight") != std::string::npos) {
                std_dev *= 0.5f;
            }
            std::normal_distribution<float> dist(0.0f, std_dev);
            for (size_t i = 0; i < p.numel; ++i) h_f32[i] = dist(rng);

            // RFC Invariant #2: Zero-initialize alpha gate rows inside shared AdaLN projections
            if (p.name == "cond.adaln_dit.weight") {
                for (int r = 2 * D; r < 3 * D; ++r) {
                    std::fill_n(h_f32.data() + static_cast<size_t>(r) * D, D, 0.0f);
                }
                for (int r = 5 * D; r < 6 * D; ++r) {
                    std::fill_n(h_f32.data() + static_cast<size_t>(r) * D, D, 0.0f);
                }
            } else if (p.name == "cond.adaln_conv.weight") {
                for (int r = 2 * C; r < 3 * C; ++r) {
                    std::fill_n(h_f32.data() + static_cast<size_t>(r) * D, D, 0.0f);
                }
            }
        }

        for (size_t i = 0; i < p.numel; ++i) h_bf16[i] = f32_to_bf16(h_f32[i]);

        p.data.copy_from_host(h_bf16.data(), p.numel, ctx_.stream);
        if (has_train_state_) {
            p.master.copy_from_host(h_f32.data(), p.numel, ctx_.stream);
            if (cfg_.enable_ema && p.group != ModuleGroup::AUX_TRAIN_HEADS) {
                if (cfg_.ema_on_cpu) {
                    p.ema_cpu = h_f32;
                } else {
                    p.ema_gpu.copy_from_host(h_bf16.data(), p.numel, ctx_.stream);
                }
            }
        }
    }

    if (has_train_state_) {
        build_static_optim_tables();
    }
    ctx_.sync();
}

BudgetReport UDiTModel::audit_parameter_budget() const {
    BudgetReport rep{};
    for (const auto& up : params_) {
        const auto& p = *up;
        switch (p.group) {
            case ModuleGroup::STEM_AND_OUT:
                rep.stem_and_out += p.numel;
                break;
            case ModuleGroup::DOWN_UP_SKIP:
                rep.down_up_skip += p.numel;
                break;
            case ModuleGroup::CONVNEXT_ENC_DEC:
                rep.convnext_enc_dec += p.numel;
                break;
            case ModuleGroup::CORE_DIT:
                rep.core_dit += p.numel;
                break;
            case ModuleGroup::TEXT_BRANCH:
                rep.text_branch += p.numel;
                break;
            case ModuleGroup::CONDITIONING:
                rep.conditioning += p.numel;
                break;
            case ModuleGroup::AUX_TRAIN_HEADS:
                rep.aux_train_heads += p.numel;
                break;
        }
        if (p.group != ModuleGroup::AUX_TRAIN_HEADS) {
            rep.backbone_total += p.numel;
            if (p.optim == OptimGroup::MUON_2D) rep.muon_params += p.numel;
            else rep.adamw_params += p.numel;
        }
    }

    // Exact MAC calculation at 1024x1024 (H_16=64, W_16=64 -> 4096; N_img=1024)
    auto calc_gmac = [&](double L) -> double {
        double D = cfg_.d_model;
        double C = cfg_.c_conv;
        double C_mid = C * cfg_.conv_expansion;
        double C_patch = 4.0 * cfg_.latent_channels;
        double FFN = cfg_.d_ffn;
        double N_tot = L + 1024.0;
        double mac = 0.0;
        // Stem + Out Head (2 * Conv3x3 at 64x64)
        mac += 2.0 * (C_patch * C * 9.0) * 4096.0;
        // Down + Up + Skip Fusion
        mac += (C * D * 4.0) * 1024.0 + (D * 4.0 * C) * 1024.0 + (2.0 * C * C) * 4096.0;
        // ConvNeXt (Enc + Dec)
        mac += (cfg_.n_enc_conv + cfg_.n_dec_conv) * (C * 49.0 + 2.0 * C * C_mid) * 4096.0;
        // Core DiT (effective passes)
        double eff_dit = cfg_.looped_dit_v11
                             ? static_cast<double>(cfg_.n_dit_blocks +
                                                   (cfg_.loop_end_block - cfg_.loop_start_block + 1))
                             : static_cast<double>(cfg_.n_dit_blocks);
        double dit_block_mac =
            (4.0 * D * D + 3.0 * D * FFN) * N_tot + 2.0 * N_tot * N_tot * D;
        mac += eff_dit * dit_block_mac;
        // Text Proj + Pool + Refiner
        mac += (cfg_.d_txt * D + D * cfg_.n_heads) * L + D * D;
        mac += cfg_.n_text_refiner * ((4.0 * D * D + 3.0 * D * FFN) * L + 2.0 * L * L * D);
        return mac * 1e-9;
    };

    rep.gmac_1024_l256 = calc_gmac(256.0);
    rep.gmac_1024_l128 = calc_gmac(128.0);
    return rep;
}

bool UDiTModel::verify_zero_init_invariants(std::string* failure_msg) const {
    auto check_all_zero = [&](const ParamTensor* p, size_t start, size_t count) -> bool {
        std::vector<bf16> host(p->numel);
        p->data.copy_to_host(host.data(), p->numel, ctx_.stream);
        ctx_.sync();
        for (size_t i = start; i < start + count; ++i) {
            if (bf16_to_f32(host[i]) != 0.0f) {
                if (failure_msg) {
                    *failure_msg = "Non-zero value in zero-init tensor " + p->name + " at index " +
                                   std::to_string(i);
                }
                return false;
            }
        }
        return true;
    };

    const int D = cfg_.d_model;
    const int C = cfg_.c_conv;

    // 1. Output Head final Conv3x3 weight & bias
    if (!check_all_zero(out_conv_w_, 0, out_conv_w_->numel)) return false;
    if (!check_all_zero(out_conv_b_, 0, out_conv_b_->numel)) return false;

    // 2. AdaLN-Single shared alpha rows (alpha1, alpha2 in DiT; alpha_c in ConvNeXt)
    if (!check_all_zero(adaln_dit_w_, static_cast<size_t>(2 * D) * D, static_cast<size_t>(D) * D))
        return false;
    if (!check_all_zero(adaln_dit_w_, static_cast<size_t>(5 * D) * D, static_cast<size_t>(D) * D))
        return false;
    if (!check_all_zero(adaln_conv_w_, static_cast<size_t>(2 * C) * D, static_cast<size_t>(C) * D))
        return false;

    // 3. Per-block AdaLN alpha rows in DiT, Text Refiner, and ConvNeXt
    for (const auto& blk : dit_blocks_) {
        if (!check_all_zero(blk.adaln_tbl, static_cast<size_t>(2) * D, D)) return false;
        if (!check_all_zero(blk.adaln_tbl, static_cast<size_t>(5) * D, D)) return false;
    }
    for (const auto& blk : text_refiner_) {
        if (!check_all_zero(blk.adaln_tbl, static_cast<size_t>(2) * D, D)) return false;
        if (!check_all_zero(blk.adaln_tbl, static_cast<size_t>(5) * D, D)) return false;
    }
    for (const auto& blk : enc_conv_) {
        if (!check_all_zero(blk.adaln_tbl, static_cast<size_t>(2) * C, C)) return false;
    }
    for (const auto& blk : dec_conv_) {
        if (!check_all_zero(blk.adaln_tbl, static_cast<size_t>(2) * C, C)) return false;
    }

    // 4. All U-Skip gates
    for (const auto* g : uskip_gates_) {
        if (!check_all_zero(g, 0, g->numel)) return false;
    }

    return true;
}

void UDiTModel::zero_grad() {
    if (!d_grad_spans_.empty()) {
        zero_tensors_multi_cuda(ctx_, d_grad_spans_.data(),
                                static_cast<int>(d_grad_spans_.size()));
    }
}

void UDiTModel::transformer_block_fwd(const TransformerBlockParams& p, const bf16* x_in,
                                      const bf16* adaln_mod, const uint8_t* text_mask, bf16* x_out,
                                      TransformerBlockAct& act, int B, int L, int H_32, int W_32,
                                      bool is_1d_text_only, bool save_act,
                                      const float* cos_sin_cache, bool skip_final_residual,
                                      const bf16* uskip_skip, const bf16* uskip_gate,
                                      bf16* uskip_x_out, const DeferredResidual* prev_res) {
    const int D = cfg_.d_model;
    const int H = cfg_.n_heads;
    const int N_img = is_1d_text_only ? 0 : (H_32 * W_32);
    const int N_tot = is_1d_text_only ? L : (L + N_img);
    const int rows = B * N_tot;
    const size_t seq_elems = static_cast<size_t>(rows) * D;
    const int wcache = use_weight_cache_ ? 1 : 0;

    const bool fuse_mxfp8 = (!save_act && cfg_.precision == PrecisionMode::MXFP8_SM120F &&
                             ctx_.is_blackwell_sm120() && (rows % 128 == 0) && (D % 128 == 0) &&
                             (D <= 2048));
    const bool fuse_fp8 = (!save_act && cfg_.precision == PrecisionMode::FP8_DYNAMIC &&
                           (rows % 16 == 0) && (D % 16 == 0) && (D <= 2048));

    auto next_fp8_slots = [&](float*& cur_amax, float*& nxt_amax) {
        int cur = ctx_.fp8_amax_toggle;
        int nxt = cur ^ 1;
        ctx_.fp8_amax_toggle = nxt;
        cur_amax = ctx_.scalar_scales + 96 + cur;
        nxt_amax = ctx_.scalar_scales + 96 + nxt;
    };

    if (save_act) {
        act.x_in.copy_from_device(x_in, seq_elems, ctx_.stream);
        act.rstd1.resize(rows, ctx_.stream);
        act.q_rstd.resize(static_cast<size_t>(rows) * H, ctx_.stream);
        act.k_rstd.resize(static_cast<size_t>(rows) * H, ctx_.stream);
        act.lse.resize(static_cast<size_t>(B) * H * N_tot, ctx_.stream);
        act.rstd2.resize(rows, ctx_.stream);
    }
    const bool use_fp8_attn =
        (!save_act &&
         (cfg_.precision == PrecisionMode::FP8_DYNAMIC ||
          cfg_.precision == PrecisionMode::MXFP8_SM120F) &&
         ctx_.is_blackwell_sm120());

    if (!fuse_mxfp8) {
        act.norm1_out.resize(seq_elems, ctx_.stream);
        act.norm2_out.resize(seq_elems, ctx_.stream);
    }
    act.qkv.resize(static_cast<size_t>(rows) * 3 * D, ctx_.stream);
    if (!use_fp8_attn) {
        act.Q.resize(seq_elems, ctx_.stream);
        act.K.resize(seq_elems, ctx_.stream);
        act.V.resize(seq_elems, ctx_.stream);
    }
    if (!(use_fp8_attn && fuse_mxfp8)) {
        act.attn_out.resize(seq_elems, ctx_.stream);
    }
    act.proj_out.resize(seq_elems, ctx_.stream);
    act.x_mid.resize(seq_elems, ctx_.stream);
    act.gate_up.resize(static_cast<size_t>(rows) * 2 * cfg_.d_ffn, ctx_.stream);
    if (!(fuse_mxfp8 && (cfg_.d_ffn % 128 == 0))) {
        act.swiglu_out.resize(static_cast<size_t>(rows) * cfg_.d_ffn, ctx_.stream);
    }
    act.ffn_out.resize(seq_elems, ctx_.stream);

    float* rstd1_p = save_act ? act.rstd1.data() : nullptr;
    float* q_rstd_p = save_act ? act.q_rstd.data() : nullptr;
    float* k_rstd_p = save_act ? act.k_rstd.data() : nullptr;
    float* lse_p = save_act ? act.lse.data() : nullptr;
    float* rstd2_p = save_act ? act.rstd2.data() : nullptr;
    const bf16* x_res =
        (uskip_skip != nullptr) ? uskip_x_out : ((prev_res != nullptr) ? prev_res->res_out : x_in);

    // 1+2. (Optional prev-block residual + U-Skip) + Pre-RMSNorm + AdaLN-Single -> QKV projection
    if (fuse_mxfp8) {
        size_t q_bytes = static_cast<size_t>(rows) * D;
        size_t sf_bytes = static_cast<size_t>(rows) * (D >> 5);
        ctx_.ensure_fp8_scratch(16, q_bytes, 16, sf_bytes);
        auto* q_buf = reinterpret_cast<fp8_e4m3*>(ctx_.fp8_buf_b);
        if (prev_res != nullptr && uskip_skip != nullptr) {
            gated_residual_uskip_rmsnorm_adaln_mxfp8_fwd(
                ctx_, prev_res->x_mid, prev_res->ffn_out, prev_res->global_mod, prev_res->table_mod,
                6, 5, uskip_skip, uskip_gate, p.norm1_w->data.data(), adaln_mod,
                p.adaln_tbl->data.data(), 6, 0, 1, uskip_x_out, q_buf, ctx_.sf_buf_b, B, L, N_img,
                D, cfg_.uskip_visual_only);
        } else if (prev_res != nullptr) {
            gated_residual_rmsnorm_adaln_mxfp8_fwd(
                ctx_, prev_res->x_mid, prev_res->ffn_out, prev_res->global_mod, prev_res->table_mod,
                6, 5, p.norm1_w->data.data(), adaln_mod, p.adaln_tbl->data.data(), 6, 0, 1,
                prev_res->res_out, q_buf, ctx_.sf_buf_b, B, N_tot, D);
        } else if (uskip_skip != nullptr) {
            uskip_rmsnorm_adaln_mxfp8_fwd(ctx_, x_in, uskip_skip, uskip_gate,
                                          p.norm1_w->data.data(), adaln_mod,
                                          p.adaln_tbl->data.data(), 6, 0, 1, uskip_x_out, q_buf,
                                          ctx_.sf_buf_b, B, L, N_img, D, cfg_.uskip_visual_only);
        } else {
            rmsnorm_adaln_mxfp8_fwd(ctx_, x_in, p.norm1_w->data.data(), adaln_mod,
                                    p.adaln_tbl->data.data(), 6, 0, 1, q_buf, ctx_.sf_buf_b, B,
                                    N_tot, D);
        }
        gemm_linear_fwd_mxfp8_prequant(ctx_, q_buf, ctx_.sf_buf_b, p.w_qkv->data.data(), nullptr,
                                       act.qkv.data(), rows, 3 * D, D, wcache);
    } else if (fuse_fp8) {
        float *cur_amax = nullptr, *nxt_amax = nullptr;
        next_fp8_slots(cur_amax, nxt_amax);
        if (prev_res != nullptr && uskip_skip != nullptr) {
            gated_residual_uskip_rmsnorm_adaln_fwd(
                ctx_, prev_res->x_mid, prev_res->ffn_out, prev_res->global_mod, prev_res->table_mod,
                6, 5, uskip_skip, uskip_gate, p.norm1_w->data.data(), adaln_mod,
                p.adaln_tbl->data.data(), 6, 0, 1, uskip_x_out, act.norm1_out.data(), rstd1_p, B, L,
                N_img, D, cfg_.uskip_visual_only, 1e-6f, cur_amax);
        } else if (prev_res != nullptr) {
            gated_residual_rmsnorm_adaln_fwd(
                ctx_, prev_res->x_mid, prev_res->ffn_out, prev_res->global_mod, prev_res->table_mod,
                6, 5, p.norm1_w->data.data(), adaln_mod, p.adaln_tbl->data.data(), 6, 0, 1,
                prev_res->res_out, act.norm1_out.data(), rstd1_p, B, N_tot, D, 1e-6f, cur_amax);
        } else if (uskip_skip != nullptr) {
            uskip_rmsnorm_adaln_fwd(ctx_, x_in, uskip_skip, uskip_gate, p.norm1_w->data.data(),
                                    adaln_mod, p.adaln_tbl->data.data(), 6, 0, 1, uskip_x_out,
                                    act.norm1_out.data(), rstd1_p, B, L, N_img, D,
                                    cfg_.uskip_visual_only, 1e-6f, cur_amax);
        } else {
            rmsnorm_adaln_fwd(ctx_, x_in, p.norm1_w->data.data(), adaln_mod,
                              p.adaln_tbl->data.data(), 6, 0, 1, act.norm1_out.data(), rstd1_p, B,
                              N_tot, D, 1e-6f, cur_amax);
        }
        gemm_linear_fwd_fp8_with_amax(ctx_, act.norm1_out.data(), cur_amax, nxt_amax,
                                      p.w_qkv->data.data(), nullptr, act.qkv.data(), rows, 3 * D, D,
                                      wcache);
    } else {
        if (prev_res != nullptr && uskip_skip != nullptr) {
            gated_residual_uskip_rmsnorm_adaln_fwd(
                ctx_, prev_res->x_mid, prev_res->ffn_out, prev_res->global_mod, prev_res->table_mod,
                6, 5, uskip_skip, uskip_gate, p.norm1_w->data.data(), adaln_mod,
                p.adaln_tbl->data.data(), 6, 0, 1, uskip_x_out, act.norm1_out.data(), rstd1_p, B, L,
                N_img, D, cfg_.uskip_visual_only);
        } else if (prev_res != nullptr) {
            gated_residual_rmsnorm_adaln_fwd(
                ctx_, prev_res->x_mid, prev_res->ffn_out, prev_res->global_mod, prev_res->table_mod,
                6, 5, p.norm1_w->data.data(), adaln_mod, p.adaln_tbl->data.data(), 6, 0, 1,
                prev_res->res_out, act.norm1_out.data(), rstd1_p, B, N_tot, D);
        } else if (uskip_skip != nullptr) {
            uskip_rmsnorm_adaln_fwd(ctx_, x_in, uskip_skip, uskip_gate, p.norm1_w->data.data(),
                                    adaln_mod, p.adaln_tbl->data.data(), 6, 0, 1, uskip_x_out,
                                    act.norm1_out.data(), rstd1_p, B, L, N_img, D,
                                    cfg_.uskip_visual_only);
        } else {
            rmsnorm_adaln_fwd(ctx_, x_in, p.norm1_w->data.data(), adaln_mod,
                              p.adaln_tbl->data.data(), 6, 0, 1, act.norm1_out.data(), rstd1_p, B,
                              N_tot, D);
        }
        gemm_linear_fwd(ctx_, act.norm1_out.data(), p.w_qkv->data.data(), nullptr, act.qkv.data(),
                        rows, 3 * D, D, cfg_.precision, wcache);
    }

    // 3+4+5. QK-RMSNorm + 3D-mRoPE + FlashAttention + W_o projection
    float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.d_head));
    if (use_fp8_attn) {
        int num_tiles = (N_tot + 63) / 64;
        size_t fp8_qkv_bytes = static_cast<size_t>(B) * H * num_tiles * 64ULL * 64ULL;
        size_t scale_elems = static_cast<size_t>(B) * H * num_tiles;
        act.Q_fp8.resize(fp8_qkv_bytes, ctx_.stream);
        act.K_fp8.resize(fp8_qkv_bytes, ctx_.stream);
        act.V_fp8_T.resize(fp8_qkv_bytes, ctx_.stream);
        act.qkv_fp8_scales.resize(3ULL * scale_elems, ctx_.stream);
        float* q_sc = act.qkv_fp8_scales.data();
        float* k_sc = q_sc + scale_elems;
        float* v_sc = k_sc + scale_elems;

        qk_rmsnorm_3d_mrope_fp8_fwd(ctx_, act.qkv.data(), p.q_norm_w->data.data(),
                                    p.k_norm_w->data.data(), text_mask, act.Q_fp8.data(),
                                    act.K_fp8.data(), act.V_fp8_T.data(), q_sc, k_sc, v_sc, B, L,
                                    H_32, W_32, H, cfg_.rope_scaling, cfg_.rope_base_grid,
                                    cfg_.rope_theta, is_1d_text_only, cos_sin_cache);

        if (fuse_mxfp8) {
            size_t q_d_bytes = static_cast<size_t>(rows) * D;
            size_t sf_d_bytes = static_cast<size_t>(rows) * (D >> 5);
            ctx_.ensure_fp8_scratch(16, q_d_bytes, 16, sf_d_bytes);
            auto* q_o = reinterpret_cast<fp8_e4m3*>(ctx_.fp8_buf_b);
            flash_attn_sm120f_fp8_fwd(ctx_, act.Q_fp8.data(), act.K_fp8.data(), act.V_fp8_T.data(),
                                      q_sc, k_sc, v_sc, text_mask, nullptr, nullptr, q_o,
                                      ctx_.sf_buf_b, B, N_tot, L, H, cfg_.d_head, scale);
            gemm_linear_fwd_mxfp8_prequant(ctx_, q_o, ctx_.sf_buf_b, p.w_o->data.data(), nullptr,
                                           act.proj_out.data(), rows, D, D, wcache);
        } else if (fuse_fp8) {
            float *cur_amax = nullptr, *nxt_amax = nullptr;
            next_fp8_slots(cur_amax, nxt_amax);
            flash_attn_sm120f_fp8_fwd(ctx_, act.Q_fp8.data(), act.K_fp8.data(), act.V_fp8_T.data(),
                                      q_sc, k_sc, v_sc, text_mask, act.attn_out.data(), cur_amax,
                                      nullptr, nullptr, B, N_tot, L, H, cfg_.d_head, scale);
            gemm_linear_fwd_fp8_with_amax(ctx_, act.attn_out.data(), cur_amax, nxt_amax,
                                          p.w_o->data.data(), nullptr, act.proj_out.data(), rows, D,
                                          D, wcache);
        } else {
            flash_attn_sm120f_fp8_fwd(ctx_, act.Q_fp8.data(), act.K_fp8.data(), act.V_fp8_T.data(),
                                      q_sc, k_sc, v_sc, text_mask, act.attn_out.data(), nullptr,
                                      nullptr, nullptr, B, N_tot, L, H, cfg_.d_head, scale);
            gemm_linear_fwd(ctx_, act.attn_out.data(), p.w_o->data.data(), nullptr,
                            act.proj_out.data(), rows, D, D, cfg_.precision, wcache);
        }
    } else {
        qk_rmsnorm_3d_mrope_fwd(ctx_, act.qkv.data(), p.q_norm_w->data.data(),
                                p.k_norm_w->data.data(), text_mask, act.Q.data(), act.K.data(),
                                act.V.data(), q_rstd_p, k_rstd_p, B, L, H_32, W_32, H,
                                cfg_.rope_scaling, cfg_.rope_base_grid, cfg_.rope_theta,
                                is_1d_text_only, cos_sin_cache);
        flash_attn_sm120f_fwd(ctx_, act.Q.data(), act.K.data(), act.V.data(), text_mask,
                              act.attn_out.data(), lse_p, B, N_tot, L, H, cfg_.d_head, scale);
        gemm_linear_fwd(ctx_, act.attn_out.data(), p.w_o->data.data(), nullptr, act.proj_out.data(),
                        rows, D, D, cfg_.precision, wcache);
    }

    if (fuse_mxfp8 && (cfg_.d_ffn % 128 == 0)) {
        size_t q_d_bytes = static_cast<size_t>(rows) * D;
        size_t sf_d_bytes = static_cast<size_t>(rows) * (D >> 5);
        ctx_.ensure_fp8_scratch(16, q_d_bytes, 16, sf_d_bytes);
        auto* q_d = reinterpret_cast<fp8_e4m3*>(ctx_.fp8_buf_b);
        gated_residual_rmsnorm_adaln_mxfp8_fwd(
            ctx_, x_res, act.proj_out.data(), adaln_mod, p.adaln_tbl->data.data(), 6, 2,
            p.norm2_w->data.data(), adaln_mod, p.adaln_tbl->data.data(), 6, 3, 4, act.x_mid.data(),
            q_d, ctx_.sf_buf_b, B, N_tot, D);
        gemm_linear_fwd_mxfp8_prequant(ctx_, q_d, ctx_.sf_buf_b, p.w_gate_up->data.data(), nullptr,
                                       act.gate_up.data(), rows, 2 * cfg_.d_ffn, D, wcache);

        size_t q_f_bytes = static_cast<size_t>(rows) * cfg_.d_ffn;
        size_t sf_f_bytes = static_cast<size_t>(rows) * (cfg_.d_ffn >> 5);
        ctx_.ensure_fp8_scratch(16, q_f_bytes, 16, sf_f_bytes);
        auto* q_f = reinterpret_cast<fp8_e4m3*>(ctx_.fp8_buf_b);
        swiglu_mxfp8_fwd(ctx_, act.gate_up.data(), q_f, ctx_.sf_buf_b, rows, cfg_.d_ffn);
        gemm_linear_fwd_mxfp8_prequant(ctx_, q_f, ctx_.sf_buf_b, p.w_down->data.data(), nullptr,
                                       act.ffn_out.data(), rows, D, cfg_.d_ffn, wcache);
    } else if (fuse_fp8 && (cfg_.d_ffn % 16 == 0)) {
        float *cur_amax = nullptr, *nxt_amax = nullptr;
        next_fp8_slots(cur_amax, nxt_amax);
        gated_residual_rmsnorm_adaln_fwd(ctx_, x_res, act.proj_out.data(), adaln_mod,
                                         p.adaln_tbl->data.data(), 6, 2, p.norm2_w->data.data(),
                                         adaln_mod, p.adaln_tbl->data.data(), 6, 3, 4,
                                         act.x_mid.data(), act.norm2_out.data(), rstd2_p, B, N_tot,
                                         D, 1e-6f, cur_amax);
        gemm_linear_fwd_fp8_with_amax(ctx_, act.norm2_out.data(), cur_amax, nxt_amax,
                                      p.w_gate_up->data.data(), nullptr, act.gate_up.data(), rows,
                                      2 * cfg_.d_ffn, D, wcache);

        next_fp8_slots(cur_amax, nxt_amax);
        swiglu_fwd(ctx_, act.gate_up.data(), act.swiglu_out.data(), rows, cfg_.d_ffn, cur_amax);
        gemm_linear_fwd_fp8_with_amax(ctx_, act.swiglu_out.data(), cur_amax, nxt_amax,
                                      p.w_down->data.data(), nullptr, act.ffn_out.data(), rows, D,
                                      cfg_.d_ffn, wcache);
    } else {
        gated_residual_rmsnorm_adaln_fwd(ctx_, x_res, act.proj_out.data(), adaln_mod,
                                         p.adaln_tbl->data.data(), 6, 2, p.norm2_w->data.data(),
                                         adaln_mod, p.adaln_tbl->data.data(), 6, 3, 4,
                                         act.x_mid.data(), act.norm2_out.data(), rstd2_p, B, N_tot,
                                         D);
        gemm_linear_fwd(ctx_, act.norm2_out.data(), p.w_gate_up->data.data(), nullptr,
                        act.gate_up.data(), rows, 2 * cfg_.d_ffn, D, cfg_.precision, wcache);
        swiglu_fwd(ctx_, act.gate_up.data(), act.swiglu_out.data(), rows, cfg_.d_ffn);
        gemm_linear_fwd(ctx_, act.swiglu_out.data(), p.w_down->data.data(), nullptr,
                        act.ffn_out.data(), rows, D, cfg_.d_ffn, cfg_.precision, wcache);
    }
    if (!skip_final_residual && x_out != nullptr) {
        gated_residual_fwd(ctx_, act.x_mid.data(), act.ffn_out.data(), adaln_mod,
                           p.adaln_tbl->data.data(), 6, 5, x_out, B, N_tot, D);
    }
}

void UDiTModel::transformer_block_bwd(const TransformerBlockParams& p, const bf16* dx_out,
                                      const bf16* adaln_mod, const uint8_t* text_mask,
                                      const TransformerBlockAct& act, bf16* dx_in, bf16* dadaln_mod,
                                      int B, int L, int H_32, int W_32, bool is_1d_text_only,
                                      const float* cos_sin_cache) {
    const int D = cfg_.d_model;
    const int H = cfg_.n_heads;
    const int N_tot = is_1d_text_only ? L : (L + H_32 * W_32);
    const int rows = B * N_tot;
    const size_t seq_elems = static_cast<size_t>(rows) * D;

    ws_tb_dx_mid_.resize(seq_elems, ctx_.stream);
    ws_tb_dffn_.resize(seq_elems, ctx_.stream);
    ws_tb_dswiglu_.resize(static_cast<size_t>(rows) * cfg_.d_ffn, ctx_.stream);
    ws_tb_dgate_up_.resize(static_cast<size_t>(rows) * 2 * cfg_.d_ffn, ctx_.stream);
    ws_tb_dnorm2_.resize(seq_elems, ctx_.stream);

    // 7. Gated residual 2 + SwiGLU FFN backward
    gated_residual_bwd(ctx_, dx_out, act.ffn_out.data(), adaln_mod, p.adaln_tbl->data.data(), 6, 5,
                       ws_tb_dx_mid_.data(), ws_tb_dffn_.data(), dadaln_mod,
                       p.adaln_tbl->grad.data(), B, N_tot, D);
    gemm_linear_bwd(ctx_, ws_tb_dffn_.data(), act.swiglu_out.data(), p.w_down->data.data(),
                    ws_tb_dswiglu_.data(), p.w_down->grad.data(), nullptr, rows, D, cfg_.d_ffn,
                    cfg_.precision, true, false);
    swiglu_bwd(ctx_, ws_tb_dswiglu_.data(), act.gate_up.data(), ws_tb_dgate_up_.data(), rows,
               cfg_.d_ffn);
    gemm_linear_bwd(ctx_, ws_tb_dgate_up_.data(), act.norm2_out.data(), p.w_gate_up->data.data(),
                    ws_tb_dnorm2_.data(), p.w_gate_up->grad.data(), nullptr, rows, 2 * cfg_.d_ffn,
                    D, cfg_.precision, true, false);

    // 6. RMSNorm + AdaLN 2 backward (reuses ws_tb_dffn_ for dx_mid_norm)
    rmsnorm_adaln_bwd(ctx_, ws_tb_dnorm2_.data(), act.x_mid.data(), p.norm2_w->data.data(),
                      adaln_mod, p.adaln_tbl->data.data(), act.rstd2.data(), 6, 3, 4,
                      ws_tb_dffn_.data(), p.norm2_w->grad.data(), dadaln_mod,
                      p.adaln_tbl->grad.data(), B, N_tot, D);
    add_inplace_bf16(ctx_, ws_tb_dx_mid_.data(), ws_tb_dffn_.data(), seq_elems);

    // 5. Gated residual 1 + W_o backward
    ws_tb_dproj_.resize(seq_elems, ctx_.stream);
    ws_tb_dattn_.resize(seq_elems, ctx_.stream);
    gated_residual_bwd(ctx_, ws_tb_dx_mid_.data(), act.proj_out.data(), adaln_mod,
                       p.adaln_tbl->data.data(), 6, 2, dx_in, ws_tb_dproj_.data(), dadaln_mod,
                       p.adaln_tbl->grad.data(), B, N_tot, D);
    gemm_linear_bwd(ctx_, ws_tb_dproj_.data(), act.attn_out.data(), p.w_o->data.data(),
                    ws_tb_dattn_.data(), p.w_o->grad.data(), nullptr, rows, D, D, cfg_.precision,
                    true, false);

    // 4. FlashAttention backward
    ws_tb_dQ_.resize(seq_elems, ctx_.stream);
    ws_tb_dK_.resize(seq_elems, ctx_.stream);
    ws_tb_dV_.resize(seq_elems, ctx_.stream);
    float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.d_head));
    flash_attn_sm120f_bwd(ctx_, act.Q.data(), act.K.data(), act.V.data(), act.attn_out.data(),
                          ws_tb_dattn_.data(), act.lse.data(), text_mask, ws_tb_dQ_.data(),
                          ws_tb_dK_.data(), ws_tb_dV_.data(), B, N_tot, L, H, cfg_.d_head, scale);

    // 3. QK-RMSNorm + 3D-mRoPE backward (using precomputed cos/sin cache)
    ws_tb_dqkv_.resize(static_cast<size_t>(rows) * 3 * D, ctx_.stream);
    qk_rmsnorm_3d_mrope_bwd(ctx_, ws_tb_dQ_.data(), ws_tb_dK_.data(), ws_tb_dV_.data(),
                            act.qkv.data(), p.q_norm_w->data.data(), p.k_norm_w->data.data(),
                            act.q_rstd.data(), act.k_rstd.data(), text_mask, ws_tb_dqkv_.data(),
                            p.q_norm_w->grad.data(), p.k_norm_w->grad.data(), B, L, H_32, W_32, H,
                            cfg_.rope_scaling, cfg_.rope_base_grid, cfg_.rope_theta,
                            is_1d_text_only, cos_sin_cache);

    // 2. W_qkv backward
    ws_tb_dnorm1_.resize(seq_elems, ctx_.stream);
    gemm_linear_bwd(ctx_, ws_tb_dqkv_.data(), act.norm1_out.data(), p.w_qkv->data.data(),
                    ws_tb_dnorm1_.data(), p.w_qkv->grad.data(), nullptr, rows, 3 * D, D,
                    cfg_.precision, true, false);

    // 1. RMSNorm + AdaLN 1 backward -> accumulate into dx_in (reuses ws_tb_dproj_ for dx_in_norm)
    rmsnorm_adaln_bwd(ctx_, ws_tb_dnorm1_.data(), act.x_in.data(), p.norm1_w->data.data(),
                      adaln_mod, p.adaln_tbl->data.data(), act.rstd1.data(), 6, 0, 1,
                      ws_tb_dproj_.data(), p.norm1_w->grad.data(), dadaln_mod,
                      p.adaln_tbl->grad.data(), B, N_tot, D);
    add_inplace_bf16(ctx_, dx_in, ws_tb_dproj_.data(), seq_elems);
}

void UDiTModel::convnext_block_fwd(const ConvNeXtBlockParams& p, const bf16* x_in,
                                   const bf16* adaln_conv, bf16* x_out, ConvNeXtBlockAct& act,
                                   int B, int H_16, int W_16, bool save_act) {
    const int C = cfg_.c_conv;
    const int C_mid = C * cfg_.conv_expansion;
    const int T = H_16 * W_16;
    const int rows = B * T;
    const size_t elems = static_cast<size_t>(rows) * C;
    const int wcache = use_weight_cache_ ? 1 : 0;

    const bool fuse_mxfp8 = (!save_act && cfg_.precision == PrecisionMode::MXFP8_SM120F &&
                             ctx_.is_blackwell_sm120() && (rows % 128 == 0) && (C % 128 == 0) &&
                             (C_mid % 128 == 0) && (C <= 2048));
    const bool fuse_fp8 = (!save_act && cfg_.precision == PrecisionMode::FP8_DYNAMIC &&
                           (rows % 16 == 0) && (C % 16 == 0) && (C_mid % 16 == 0) && (C <= 2048));

    if (save_act) {
        act.x_in.copy_from_device(x_in, elems, ctx_.stream);
        act.rstd.resize(rows, ctx_.stream);
    }
    act.dw_out.resize(elems, ctx_.stream);
    if (!fuse_mxfp8) {
        act.mod_out.resize(elems, ctx_.stream);
        act.act_out.resize(static_cast<size_t>(rows) * C_mid, ctx_.stream);
    }
    act.pw1_out.resize(static_cast<size_t>(rows) * C_mid, ctx_.stream);
    act.pw2_out.resize(elems, ctx_.stream);

    depthwise_conv7x7_nhwc_fwd(ctx_, x_in, p.dw_w->data.data(), act.dw_out.data(), B, H_16, W_16,
                               C);

    if (fuse_mxfp8) {
        size_t q1_bytes = static_cast<size_t>(rows) * C;
        size_t sf1_bytes = static_cast<size_t>(rows) * (C >> 5);
        ctx_.ensure_fp8_scratch(16, q1_bytes, 16, sf1_bytes);
        auto* q1 = reinterpret_cast<fp8_e4m3*>(ctx_.fp8_buf_b);
        rmsnorm_adaln_mxfp8_fwd(ctx_, act.dw_out.data(), p.norm_w->data.data(), adaln_conv,
                                p.adaln_tbl->data.data(), 3, 0, 1, q1, ctx_.sf_buf_b, B, T, C);
        gemm_linear_fwd_mxfp8_prequant(ctx_, q1, ctx_.sf_buf_b, p.pw1_w->data.data(),
                                       p.pw1_b->data.data(), act.pw1_out.data(), rows, C_mid, C,
                                       wcache);

        size_t q2_bytes = static_cast<size_t>(rows) * C_mid;
        size_t sf2_bytes = static_cast<size_t>(rows) * (C_mid >> 5);
        ctx_.ensure_fp8_scratch(16, q2_bytes, 16, sf2_bytes);
        auto* q2 = reinterpret_cast<fp8_e4m3*>(ctx_.fp8_buf_b);
        gelu_mxfp8_fwd(ctx_, act.pw1_out.data(), q2, ctx_.sf_buf_b, rows, C_mid);
        gemm_linear_fwd_mxfp8_prequant(ctx_, q2, ctx_.sf_buf_b, p.pw2_w->data.data(),
                                       p.pw2_b->data.data(), act.pw2_out.data(), rows, C, C_mid,
                                       wcache);
    } else if (fuse_fp8) {
        int cur = ctx_.fp8_amax_toggle;
        int nxt = cur ^ 1;
        ctx_.fp8_amax_toggle = nxt;
        float* cur_amax = ctx_.scalar_scales + 96 + cur;
        float* nxt_amax = ctx_.scalar_scales + 96 + nxt;
        rmsnorm_adaln_fwd(ctx_, act.dw_out.data(), p.norm_w->data.data(), adaln_conv,
                          p.adaln_tbl->data.data(), 3, 0, 1, act.mod_out.data(), nullptr, B, T, C,
                          1e-6f, cur_amax);
        gemm_linear_fwd_fp8_with_amax(ctx_, act.mod_out.data(), cur_amax, nxt_amax,
                                      p.pw1_w->data.data(), p.pw1_b->data.data(),
                                      act.pw1_out.data(), rows, C_mid, C, wcache);

        cur = ctx_.fp8_amax_toggle;
        nxt = cur ^ 1;
        ctx_.fp8_amax_toggle = nxt;
        cur_amax = ctx_.scalar_scales + 96 + cur;
        nxt_amax = ctx_.scalar_scales + 96 + nxt;
        gelu_fwd(ctx_, act.pw1_out.data(), act.act_out.data(), static_cast<size_t>(rows) * C_mid,
                 cur_amax);
        gemm_linear_fwd_fp8_with_amax(ctx_, act.act_out.data(), cur_amax, nxt_amax,
                                      p.pw2_w->data.data(), p.pw2_b->data.data(),
                                      act.pw2_out.data(), rows, C, C_mid, wcache);
    } else {
        rmsnorm_adaln_fwd(ctx_, act.dw_out.data(), p.norm_w->data.data(), adaln_conv,
                          p.adaln_tbl->data.data(), 3, 0, 1, act.mod_out.data(),
                          save_act ? act.rstd.data() : nullptr, B, T, C);
        gemm_linear_fwd(ctx_, act.mod_out.data(), p.pw1_w->data.data(), p.pw1_b->data.data(),
                        act.pw1_out.data(), rows, C_mid, C, cfg_.precision, wcache);
        gelu_fwd(ctx_, act.pw1_out.data(), act.act_out.data(), static_cast<size_t>(rows) * C_mid);
        gemm_linear_fwd(ctx_, act.act_out.data(), p.pw2_w->data.data(), p.pw2_b->data.data(),
                        act.pw2_out.data(), rows, C, C_mid, cfg_.precision, wcache);
    }
    if (x_out != nullptr) {
        gated_residual_fwd(ctx_, x_in, act.pw2_out.data(), adaln_conv, p.adaln_tbl->data.data(), 3,
                           2, x_out, B, T, C);
    }
}

void UDiTModel::convnext_block_bwd(const ConvNeXtBlockParams& p, const bf16* dx_out,
                                   const bf16* adaln_conv, const ConvNeXtBlockAct& act, bf16* dx_in,
                                   bf16* dadaln_conv, int B, int H_16, int W_16) {
    const int C = cfg_.c_conv;
    const int C_mid = C * cfg_.conv_expansion;
    const int T = H_16 * W_16;
    const int rows = B * T;
    const size_t elems = static_cast<size_t>(rows) * C;

    ws_cb_dpw2_.resize(elems, ctx_.stream);
    ws_cb_dact_.resize(static_cast<size_t>(rows) * C_mid, ctx_.stream);
    ws_cb_dpw1_.resize(static_cast<size_t>(rows) * C_mid, ctx_.stream);
    ws_cb_dmod_.resize(elems, ctx_.stream);
    ws_cb_ddw_.resize(elems, ctx_.stream);

    gated_residual_bwd(ctx_, dx_out, act.pw2_out.data(), adaln_conv, p.adaln_tbl->data.data(), 3, 2,
                       dx_in, ws_cb_dpw2_.data(), dadaln_conv, p.adaln_tbl->grad.data(), B, T, C);
    gemm_linear_bwd(ctx_, ws_cb_dpw2_.data(), act.act_out.data(), p.pw2_w->data.data(),
                    ws_cb_dact_.data(), p.pw2_w->grad.data(), p.pw2_b->grad.data(), rows, C, C_mid,
                    cfg_.precision, true, false);
    gelu_bwd(ctx_, ws_cb_dact_.data(), act.pw1_out.data(), ws_cb_dpw1_.data(),
             static_cast<size_t>(rows) * C_mid);
    gemm_linear_bwd(ctx_, ws_cb_dpw1_.data(), act.mod_out.data(), p.pw1_w->data.data(),
                    ws_cb_dmod_.data(), p.pw1_w->grad.data(), p.pw1_b->grad.data(), rows, C_mid, C,
                    cfg_.precision, true, false);
    rmsnorm_adaln_bwd(ctx_, ws_cb_dmod_.data(), act.dw_out.data(), p.norm_w->data.data(),
                      adaln_conv, p.adaln_tbl->data.data(), act.rstd.data(), 3, 0, 1,
                      ws_cb_ddw_.data(), p.norm_w->grad.data(), dadaln_conv,
                      p.adaln_tbl->grad.data(), B, T, C);
    // Reuse ws_cb_dpw2_ for dx_dw
    depthwise_conv7x7_nhwc_bwd(ctx_, ws_cb_ddw_.data(), act.x_in.data(), p.dw_w->data.data(),
                               ws_cb_dpw2_.data(), p.dw_w->grad.data(), B, H_16, W_16, C);
    add_inplace_bf16(ctx_, dx_in, ws_cb_dpw2_.data(), elems);
}

void UDiTModel::prepare_text_cache(const bf16* txt_hidden, const uint8_t* text_mask, int B, int L,
                                   int H, int W, ForwardOutputs& out) {
    if (B <= 0) {
        throw std::invalid_argument("B must be > 0");
    }
    if (H <= 0 || W <= 0 || H % 32 != 0 || W % 32 != 0) {
        throw std::invalid_argument("H and W must be positive multiples of 32px");
    }
    if (L <= 0 || L > cfg_.max_text_len) {
        throw std::invalid_argument("L must be in [1, max_text_len]");
    }

    const int D = cfg_.d_model;
    const int H_32 = H / 32;
    const int W_32 = W / 32;
    const int N_tot = L + H_32 * W_32;
    const int wcache = use_weight_cache_ ? 1 : 0;

    const void* prev_txt_proj = act_txt_proj_.data();
    const void* prev_pool_emb = act_pool_emb_.data();
    const void* prev_rope_txt = rope_cos_sin_txt_.data();
    const void* prev_rope_dit = rope_cos_sin_dit_.data();
    const void* prev_c_pool = out.c_pool.data();

    act_txt_norm_.resize(static_cast<size_t>(B) * L * cfg_.d_txt, ctx_.stream);
    act_txt_proj_.resize(static_cast<size_t>(B) * L * D, ctx_.stream);
    rmsnorm_fwd(ctx_, txt_hidden, txt_proj_norm_->data.data(), act_txt_norm_.data(), nullptr,
                B * L, cfg_.d_txt);
    gemm_linear_fwd(ctx_, act_txt_norm_.data(), txt_proj_w_->data.data(), txt_proj_b_->data.data(),
                    act_txt_proj_.data(), B * L, D, cfg_.d_txt, PrecisionMode::BF16_BASE, wcache);

    act_pool_norm_.resize(static_cast<size_t>(B) * L * D, ctx_.stream);
    act_pool_logits_.resize(static_cast<size_t>(B) * L * cfg_.n_heads, ctx_.stream);
    act_pool_weights_.resize(static_cast<size_t>(B) * cfg_.n_heads * L, ctx_.stream);
    act_pool_weighted_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    act_c_pool_.resize(static_cast<size_t>(B) * D, ctx_.stream);

    rmsnorm_fwd(ctx_, act_txt_proj_.data(), txt_pool_norm_->data.data(), act_pool_norm_.data(),
                nullptr, B * L, D);
    gemm_linear_fwd(ctx_, act_pool_norm_.data(), txt_pool_score_w_->data.data(), nullptr,
                    act_pool_logits_.data(), B * L, cfg_.n_heads, D, PrecisionMode::BF16_BASE,
                    wcache);
    masked_attn_pool_fwd(ctx_, act_pool_norm_.data(), act_pool_logits_.data(), text_mask,
                         act_pool_weighted_.data(), act_pool_weights_.data(), B, L, cfg_.n_heads,
                         cfg_.d_head);
    gemm_linear_fwd(ctx_, act_pool_weighted_.data(), txt_pool_out_w_->data.data(),
                    txt_pool_out_b_->data.data(), act_c_pool_.data(), B, D, D,
                    PrecisionMode::BF16_BASE, wcache);

    act_pool_silu_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    act_pool_emb_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    silu_fwd(ctx_, act_c_pool_.data(), act_pool_silu_.data(), static_cast<size_t>(B) * D);
    gemm_linear_fwd(ctx_, act_pool_silu_.data(), pool_fc_w_->data.data(), pool_fc_b_->data.data(),
                    act_pool_emb_.data(), B, D, D, PrecisionMode::BF16_BASE, wcache);

    out.c_pool.copy_from_device(act_c_pool_.data(), static_cast<size_t>(B) * D, ctx_.stream);

    rope_l_valid_.resize(static_cast<size_t>(B), ctx_.stream);
    rope_cos_sin_txt_.resize(static_cast<size_t>(B) * L * 64, ctx_.stream);
    prepare_3d_mrope_cache(ctx_, text_mask, B, L, 0, 0, cfg_.rope_scaling, cfg_.rope_base_grid,
                           cfg_.rope_theta, true, rope_cos_sin_txt_.data(), rope_l_valid_.data());

    rope_cos_sin_dit_.resize(static_cast<size_t>(B) * N_tot * 64, ctx_.stream);
    prepare_3d_mrope_cache(ctx_, text_mask, B, L, H_32, W_32, cfg_.rope_scaling,
                           cfg_.rope_base_grid, cfg_.rope_theta, false, rope_cos_sin_dit_.data(),
                           rope_l_valid_.data());

    txt_cache_valid_ = true;
    txt_cache_ptr_ = txt_hidden;
    txt_cache_mask_ptr_ = text_mask;
    txt_cache_B_ = B;
    txt_cache_L_ = L;
    rope_dit_cache_valid_ = true;
    rope_dit_cache_H32_ = H_32;
    rope_dit_cache_W32_ = W_32;

    if (prev_txt_proj != act_txt_proj_.data() || prev_pool_emb != act_pool_emb_.data() ||
        prev_rope_txt != rope_cos_sin_txt_.data() || prev_rope_dit != rope_cos_sin_dit_.data() ||
        prev_c_pool != out.c_pool.data()) {
        ++model_graph_epoch_;
    }
}

void UDiTModel::forward(const bf16* x_t, const float* t_dev, const bf16* txt_hidden,
                        const uint8_t* text_mask, int B, int L, int H, int W, ForwardOutputs& out,
                        bool save_for_backward, bool run_repa, bool run_distill, bool run_disc,
                        bool stop_after_dit, bool reuse_text_cache) {
    if (B <= 0) {
        throw std::invalid_argument("B must be > 0");
    }
    if (H <= 0 || W <= 0 || H % 32 != 0 || W % 32 != 0) {
        throw std::invalid_argument("H and W must be positive multiples of 32px");
    }
    if (L <= 0 || L > cfg_.max_text_len) {
        throw std::invalid_argument("L must be in [1, max_text_len]");
    }

    if (save_for_backward || B != cached_B_ || L != cached_L_ || H != cached_H_ || W != cached_W_) {
        ++model_graph_epoch_;
    }

    cached_B_ = B;
    cached_L_ = L;
    cached_H_ = H;
    cached_W_ = W;
    cached_run_repa_ = run_repa && has_aux_heads_;
    cached_run_distill_ = run_distill && has_aux_heads_;
    cached_run_disc_ = run_disc && has_aux_heads_;
    cached_x_t_ = x_t;
    cached_txt_in_ = txt_hidden;
    cached_mask_ = text_mask;

    const int D = cfg_.d_model;
    const int C = cfg_.c_conv;
    const int C_patch = 4 * cfg_.latent_channels;
    const int H_8 = H / 8, W_8 = W / 8;
    const int H_16 = H / 16, W_16 = W / 16;
    const int H_32 = H / 32, W_32 = W / 32;
    const int N_img = H_32 * W_32;
    const int N_tot = L + N_img;
    const int spatial16 = B * H_16 * W_16;
    const int spatial32 = B * N_img;
    const int wcache = use_weight_cache_ ? 1 : 0;

    // ------------------------------------------------------------------------
    // Stage 1: Text Projector + Masked Attention Pooler + Global Conditioning
    // ------------------------------------------------------------------------
    // Only timestep-invariant outputs (act_txt_proj_, act_c_pool_, rope_cos_sin_txt_) may be
    // reused when the caller explicitly guarantees unchanged prompt contents (reuse_text_cache).
    bool txt_cache_hit = (reuse_text_cache && !save_for_backward && txt_cache_valid_ &&
                          txt_cache_ptr_ == txt_hidden && txt_cache_mask_ptr_ == text_mask &&
                          txt_cache_B_ == B && txt_cache_L_ == L);
    if (save_for_backward || !reuse_text_cache) {
        txt_cache_valid_ = false;
        rope_dit_cache_valid_ = false;
    }

    if (!txt_cache_hit) {
        act_txt_norm_.resize(static_cast<size_t>(B) * L * cfg_.d_txt, ctx_.stream);
        act_txt_rstd_.resize(static_cast<size_t>(B) * L, ctx_.stream);
        act_txt_proj_.resize(static_cast<size_t>(B) * L * D, ctx_.stream);
        rmsnorm_fwd(ctx_, txt_hidden, txt_proj_norm_->data.data(), act_txt_norm_.data(),
                    act_txt_rstd_.data(), B * L, cfg_.d_txt);
        gemm_linear_fwd(ctx_, act_txt_norm_.data(), txt_proj_w_->data.data(),
                        txt_proj_b_->data.data(), act_txt_proj_.data(), B * L, D, cfg_.d_txt,
                        PrecisionMode::BF16_BASE, wcache);

        act_pool_norm_.resize(static_cast<size_t>(B) * L * D, ctx_.stream);
        act_pool_rstd_.resize(static_cast<size_t>(B) * L, ctx_.stream);
        act_pool_logits_.resize(static_cast<size_t>(B) * L * cfg_.n_heads, ctx_.stream);
        act_pool_weights_.resize(static_cast<size_t>(B) * cfg_.n_heads * L, ctx_.stream);
        act_pool_weighted_.resize(static_cast<size_t>(B) * D, ctx_.stream);
        act_c_pool_.resize(static_cast<size_t>(B) * D, ctx_.stream);

        rmsnorm_fwd(ctx_, act_txt_proj_.data(), txt_pool_norm_->data.data(), act_pool_norm_.data(),
                    act_pool_rstd_.data(), B * L, D);
        gemm_linear_fwd(ctx_, act_pool_norm_.data(), txt_pool_score_w_->data.data(), nullptr,
                        act_pool_logits_.data(), B * L, cfg_.n_heads, D, PrecisionMode::BF16_BASE,
                        wcache);
        masked_attn_pool_fwd(ctx_, act_pool_norm_.data(), act_pool_logits_.data(), text_mask,
                             act_pool_weighted_.data(), act_pool_weights_.data(), B, L,
                             cfg_.n_heads, cfg_.d_head);
        gemm_linear_fwd(ctx_, act_pool_weighted_.data(), txt_pool_out_w_->data.data(),
                        txt_pool_out_b_->data.data(), act_c_pool_.data(), B, D, D,
                        PrecisionMode::BF16_BASE, wcache);

        // Precompute timestep-invariant MLP_pool(c_pool) once per prompt
        act_pool_silu_.resize(static_cast<size_t>(B) * D, ctx_.stream);
        act_pool_emb_.resize(static_cast<size_t>(B) * D, ctx_.stream);
        silu_fwd(ctx_, act_c_pool_.data(), act_pool_silu_.data(), static_cast<size_t>(B) * D);
        gemm_linear_fwd(ctx_, act_pool_silu_.data(), pool_fc_w_->data.data(),
                        pool_fc_b_->data.data(), act_pool_emb_.data(), B, D, D,
                        PrecisionMode::BF16_BASE, wcache);

        rope_l_valid_.resize(static_cast<size_t>(B), ctx_.stream);
        rope_cos_sin_txt_.resize(static_cast<size_t>(B) * L * 64, ctx_.stream);
        prepare_3d_mrope_cache(ctx_, text_mask, B, L, 0, 0, cfg_.rope_scaling, cfg_.rope_base_grid,
                               cfg_.rope_theta, true, rope_cos_sin_txt_.data(),
                               rope_l_valid_.data());

        if (!save_for_backward) {
            txt_cache_valid_ = true;
            txt_cache_ptr_ = txt_hidden;
            txt_cache_mask_ptr_ = text_mask;
            txt_cache_B_ = B;
            txt_cache_L_ = L;
        }
    }
    if (!txt_cache_hit || out.c_pool.size() != static_cast<size_t>(B) * D) {
        out.c_pool.copy_from_device(act_c_pool_.data(), static_cast<size_t>(B) * D, ctx_.stream);
    }

    // Global Conditioning: e = MLP_t(Sinusoidal256(t)) + MLP_pool(c_pool)
    // Reset ping-pong FP8 amax slots deterministically on GPU inside sinusoidal_timestep_kernel
    ctx_.fp8_amax_toggle = 0;
    act_t_sin_.resize(static_cast<size_t>(B) * cfg_.time_sin_dim, ctx_.stream);
    act_t_fc1_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    act_t_silu_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    act_t_emb_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    sinusoidal_timestep_256_fwd(ctx_, t_dev, act_t_sin_.data(), B, cfg_.time_sin_dim,
                                ctx_.scalar_scales + 96);
    gemm_linear_fwd(ctx_, act_t_sin_.data(), time_fc1_w_->data.data(), time_fc1_b_->data.data(),
                    act_t_fc1_.data(), B, D, cfg_.time_sin_dim, PrecisionMode::BF16_BASE, wcache);
    silu_fwd(ctx_, act_t_fc1_.data(), act_t_silu_.data(), static_cast<size_t>(B) * D);
    gemm_linear_fwd(ctx_, act_t_silu_.data(), time_fc2_w_->data.data(), time_fc2_b_->data.data(),
                    act_t_emb_.data(), B, D, D, PrecisionMode::BF16_BASE, wcache);

    act_e_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    act_e_silu_.resize(static_cast<size_t>(B) * D, ctx_.stream);
    add_bf16(ctx_, act_t_emb_.data(), act_pool_emb_.data(), act_e_.data(),
             static_cast<size_t>(B) * D);
    silu_fwd(ctx_, act_e_.data(), act_e_silu_.data(), static_cast<size_t>(B) * D);

    act_adaln_dit_.resize(static_cast<size_t>(B) * 6 * D, ctx_.stream);
    act_adaln_conv_.resize(static_cast<size_t>(B) * 3 * C, ctx_.stream);
    gemm_linear_fwd(ctx_, act_e_silu_.data(), adaln_dit_w_->data.data(), nullptr,
                    act_adaln_dit_.data(), B, 6 * D, D, PrecisionMode::BF16_BASE, wcache);
    gemm_linear_fwd(ctx_, act_e_silu_.data(), adaln_conv_w_->data.data(), nullptr,
                    act_adaln_conv_.data(), B, 3 * C, D, PrecisionMode::BF16_BASE, wcache);

    if (cfg_.looped_dit_v11) {
        for (int it = 0; it < 2; ++it) {
            act_e_loop_[it].resize(static_cast<size_t>(B) * D, ctx_.stream);
            act_e_loop_silu_[it].resize(static_cast<size_t>(B) * D, ctx_.stream);
            act_adaln_dit_loop_[it].resize(static_cast<size_t>(B) * 6 * D, ctx_.stream);
            int blks = static_cast<int>(ceil_div(static_cast<size_t>(B) * D, 256ULL));
            broadcast_add_row_bf16_kernel<<<blks, 256, 0, ctx_.stream>>>(
                act_e_.data(), iter_emb_->data.data() + static_cast<size_t>(it) * D,
                act_e_loop_[it].data(), B, D);
            UDIT_CUDA_CHECK(cudaGetLastError());
            silu_fwd(ctx_, act_e_loop_[it].data(), act_e_loop_silu_[it].data(),
                     static_cast<size_t>(B) * D);
            gemm_linear_fwd(ctx_, act_e_loop_silu_[it].data(), adaln_dit_w_->data.data(), nullptr,
                            act_adaln_dit_loop_[it].data(), B, 6 * D, D, PrecisionMode::BF16_BASE,
                            wcache);
        }
    }

    // Text Refiner (2 bidirectional 1D-RoPE blocks; always executed because it is conditioned on
    // timestep-dependent act_adaln_dit_)
    {
        const size_t txt_elems = static_cast<size_t>(B) * L * D;
        act_txt_refined_.resize(txt_elems, ctx_.stream);
        if (cfg_.n_text_refiner == 0) {
            act_txt_refined_.copy_from_device(act_txt_proj_.data(), txt_elems, ctx_.stream);
        } else {
            if (save_for_backward) {
                act_refiner_.resize(cfg_.n_text_refiner);
            }
            if (cfg_.n_text_refiner > 1) {
                ws_txt_a_.resize(txt_elems, ctx_.stream);
                ws_txt_b_.resize(txt_elems, ctx_.stream);
            }
            const bf16* txt_in_p = act_txt_proj_.data();
            DeferredResidual txt_pending{};
            bool has_txt_pending = false;
            for (int i = 0; i < cfg_.n_text_refiner; ++i) {
                bf16* txt_out_p = (i == cfg_.n_text_refiner - 1)
                                      ? act_txt_refined_.data()
                                      : ((i % 2 == 0) ? ws_txt_a_.data() : ws_txt_b_.data());
                TransformerBlockAct& slot =
                    save_for_backward ? act_refiner_[i] : act_dit_scratch_;
                bool defer_res = (!save_for_backward) && (i + 1 < cfg_.n_text_refiner);
                transformer_block_fwd(text_refiner_[i], txt_in_p, act_adaln_dit_.data(), text_mask,
                                      txt_out_p, slot, B, L, 0, 0, true, save_for_backward,
                                      rope_cos_sin_txt_.data(), defer_res, nullptr, nullptr,
                                      nullptr, has_txt_pending ? &txt_pending : nullptr);
                if (defer_res) {
                    txt_pending = {slot.x_mid.data(), slot.ffn_out.data(), act_adaln_dit_.data(),
                                   text_refiner_[i].adaln_tbl->data.data(), txt_out_p};
                    has_txt_pending = true;
                } else {
                    has_txt_pending = false;
                }
                txt_in_p = txt_out_p;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Input Stem (stride 8 -> stride 16)
    // ------------------------------------------------------------------------
    act_unshuf_.resize(static_cast<size_t>(spatial16) * C_patch, ctx_.stream);
    act_stem_col_.resize(static_cast<size_t>(spatial16) * C_patch * 9, ctx_.stream);
    act_stem_out_.resize(static_cast<size_t>(spatial16) * C, ctx_.stream);
    pixel_unshuffle2_nchw_to_nhwc_fwd(ctx_, x_t, act_unshuf_.data(), B, cfg_.latent_channels, H_8,
                                      W_8);
    im2col_3x3_nhwc(ctx_, act_unshuf_.data(), act_stem_col_.data(), B, H_16, W_16, C_patch);
    gemm_linear_fwd(ctx_, act_stem_col_.data(), stem_conv_w_->data.data(),
                    stem_conv_b_->data.data(), act_stem_out_.data(), spatial16, C, C_patch * 9,
                    PrecisionMode::BF16_BASE, wcache);

    // ------------------------------------------------------------------------
    // Stage 3: Encoder ConvNeXt (8 blocks at stride 16, 64x64)
    // ------------------------------------------------------------------------
    const size_t conv_elems = static_cast<size_t>(spatial16) * C;
    act_h_enc64_.resize(conv_elems, ctx_.stream);
    if (cfg_.n_enc_conv == 0) {
        act_h_enc64_.copy_from_device(act_stem_out_.data(), conv_elems, ctx_.stream);
    } else {
        if (save_for_backward) {
            if (cfg_.grad_checkpoint_convnext) {
                act_enc_conv_inputs_.resize(cfg_.n_enc_conv);
            } else {
                act_enc_conv_.resize(cfg_.n_enc_conv);
            }
        }
        if (cfg_.n_enc_conv > 1) {
            ws_conv_a_.resize(conv_elems, ctx_.stream);
            ws_conv_b_.resize(conv_elems, ctx_.stream);
        }
        const bf16* conv_in_p = act_stem_out_.data();
        for (int i = 0; i < cfg_.n_enc_conv; ++i) {
            bf16* conv_out_p = (i == cfg_.n_enc_conv - 1)
                                   ? act_h_enc64_.data()
                                   : ((i % 2 == 0) ? ws_conv_a_.data() : ws_conv_b_.data());
            if (save_for_backward && cfg_.grad_checkpoint_convnext) {
                act_enc_conv_inputs_[i].copy_from_device(conv_in_p, conv_elems, ctx_.stream);
            }
            bool store_full = save_for_backward && !cfg_.grad_checkpoint_convnext;
            ConvNeXtBlockAct& act_slot = store_full ? act_enc_conv_[i] : act_conv_scratch_;
            convnext_block_fwd(enc_conv_[i], conv_in_p, act_adaln_conv_.data(), conv_out_p,
                               act_slot, B, H_16, W_16, store_full);
            conv_in_p = conv_out_p;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: Downsample (stride 16 -> stride 32)
    // ------------------------------------------------------------------------
    act_down_patches_.resize(static_cast<size_t>(spatial32) * 4 * C, ctx_.stream);
    act_h_img_in_.resize(static_cast<size_t>(spatial32) * D, ctx_.stream);
    patch2x2_fold_nhwc(ctx_, act_h_enc64_.data(), act_down_patches_.data(), B, H_16, W_16, C);
    gemm_linear_fwd(ctx_, act_down_patches_.data(), down_conv_w_->data.data(),
                    down_conv_b_->data.data(), act_h_img_in_.data(), spatial32, D, 4 * C,
                    PrecisionMode::BF16_BASE, wcache);

    // ------------------------------------------------------------------------
    // Stage 5: Core Single-Stream DiT (26 blocks, or 34 effective in Looped-DiT v1.1)
    // ------------------------------------------------------------------------
    const size_t z_elems = static_cast<size_t>(B) * N_tot * D;
    act_z0_.resize(z_elems, ctx_.stream);
    concat_seq_fwd(ctx_, act_txt_refined_.data(), act_h_img_in_.data(), act_z0_.data(), B, L, N_img,
                   D);

    // Precompute 3D-mRoPE cos/sin table ONCE per prompt + resolution for all Core DiT blocks
    bool dit_rope_hit = (txt_cache_hit && rope_dit_cache_valid_ && rope_dit_cache_H32_ == H_32 &&
                         rope_dit_cache_W32_ == W_32);
    if (!dit_rope_hit) {
        rope_l_valid_.resize(static_cast<size_t>(B), ctx_.stream);
        rope_cos_sin_dit_.resize(static_cast<size_t>(B) * N_tot * 64, ctx_.stream);
        prepare_3d_mrope_cache(ctx_, text_mask, B, L, H_32, W_32, cfg_.rope_scaling,
                               cfg_.rope_base_grid, cfg_.rope_theta, false,
                               rope_cos_sin_dit_.data(), rope_l_valid_.data());
        if (!save_for_backward && txt_cache_valid_) {
            rope_dit_cache_valid_ = true;
            rope_dit_cache_H32_ = H_32;
            rope_dit_cache_W32_ = W_32;
        }
    }

    // Build execution schedule
    dit_schedule_.clear();
    const int half = cfg_.n_dit_blocks / 2;
    auto push_step = [&](int blk, int loop_it) {
        int uskip_src = -1;
        if (blk >= half) {
            int i = (cfg_.n_dit_blocks - 1) - blk;
            // RFC Section 5: disable inner U-skips inside loop range when looped_dit_v11 == true
            bool in_loop_skip = cfg_.looped_dit_v11 && (i >= cfg_.loop_start_block);
            if (!in_loop_skip) uskip_src = i;
        }
        dit_schedule_.push_back({blk, loop_it, uskip_src});
    };

    if (!cfg_.looped_dit_v11) {
        for (int b = 0; b < cfg_.n_dit_blocks; ++b) push_step(b, -1);
    } else {
        for (int b = 0; b < cfg_.loop_start_block; ++b) push_step(b, -1);
        for (int it = 0; it < 2; ++it) {
            for (int b = cfg_.loop_start_block; b <= cfg_.loop_end_block; ++b) push_step(b, it);
        }
        for (int b = cfg_.loop_end_block + 1; b < cfg_.n_dit_blocks; ++b) push_step(b, -1);
    }
    last_dit_passes_ = static_cast<int>(dit_schedule_.size());

    if (save_for_backward && cfg_.grad_checkpoint_dit) {
        act_dit_inputs_.resize(dit_schedule_.size());
    }
    if (save_for_backward && !cfg_.grad_checkpoint_dit) {
        act_dit_full_.resize(dit_schedule_.size());
    }
    act_uskip_saved_.resize(half);

    act_z_final_.resize(z_elems, ctx_.stream);
    if (dit_schedule_.size() > 1) {
        ws_dit_a_.resize(z_elems, ctx_.stream);
        ws_dit_b_.resize(z_elems, ctx_.stream);
    }
    ws_dit_in_.resize(z_elems, ctx_.stream);

    const bf16* z_cur = act_z0_.data();
    DeferredResidual dit_pending{};
    bool has_dit_pending = false;
    for (size_t s = 0; s < dit_schedule_.size(); ++s) {
        const auto& rec = dit_schedule_[s];
        const bf16* mod_ptr =
            (rec.loop_iter >= 0) ? act_adaln_dit_loop_[rec.loop_iter].data() : act_adaln_dit_.data();

        const bf16* z_block_in = z_cur;
        const bf16* fused_uskip_skip = nullptr;
        const bf16* fused_uskip_gate = nullptr;
        bf16* fused_uskip_out = nullptr;
        if (rec.uskip_src_idx >= 0) {
            if (!save_for_backward) {
                fused_uskip_skip = act_uskip_saved_[rec.uskip_src_idx].data();
                fused_uskip_gate = uskip_gates_[rec.uskip_src_idx]->data.data();
                fused_uskip_out = ws_dit_in_.data();
            } else {
                uskip_add_fwd(ctx_, z_cur, act_uskip_saved_[rec.uskip_src_idx].data(),
                              uskip_gates_[rec.uskip_src_idx]->data.data(), ws_dit_in_.data(), B, L,
                              N_img, D, cfg_.uskip_visual_only);
                z_block_in = ws_dit_in_.data();
            }
        }

        if (save_for_backward && cfg_.grad_checkpoint_dit) {
            act_dit_inputs_[s].copy_from_device(z_block_in, z_elems, ctx_.stream);
        }

        // Zero-copy U-Skip: encoder blocks write directly into act_uskip_saved_[block_idx]
        bool need_uskip_save =
            (rec.block_idx < half && (!cfg_.looped_dit_v11 || rec.block_idx < cfg_.loop_start_block));
        bf16* z_nxt = nullptr;
        if (s == dit_schedule_.size() - 1) {
            z_nxt = act_z_final_.data();
        } else if (need_uskip_save) {
            act_uskip_saved_[rec.block_idx].resize(z_elems, ctx_.stream);
            z_nxt = act_uskip_saved_[rec.block_idx].data();
        } else {
            z_nxt = (s % 2 == 0) ? ws_dit_a_.data() : ws_dit_b_.data();
        }

        // REPA tap after block 9 (final pass if looped)
        bool is_repa_step = (rec.block_idx == cfg_.repa_tap_block) &&
                            (!cfg_.looped_dit_v11 || rec.loop_iter == 1 ||
                             cfg_.repa_tap_block < cfg_.loop_start_block ||
                             cfg_.repa_tap_block > cfg_.loop_end_block);
        // Defer final residual into next block's (U-Skip +) RMSNorm + AdaLN when safe
        bool next_reads_my_uskip =
            (s + 1 < dit_schedule_.size() && need_uskip_save &&
             dit_schedule_[s + 1].uskip_src_idx == rec.block_idx);
        bool defer_final_res = (!save_for_backward) && (s + 1 < dit_schedule_.size()) &&
                               !(cached_run_repa_ && is_repa_step) && !next_reads_my_uskip;

        bool store_full = save_for_backward && !cfg_.grad_checkpoint_dit;
        TransformerBlockAct& act_slot = store_full ? act_dit_full_[s] : act_dit_scratch_;
        transformer_block_fwd(dit_blocks_[rec.block_idx], z_block_in, mod_ptr, text_mask, z_nxt,
                              act_slot, B, L, H_32, W_32, false, store_full,
                              rope_cos_sin_dit_.data(), defer_final_res, fused_uskip_skip,
                              fused_uskip_gate, fused_uskip_out,
                              has_dit_pending ? &dit_pending : nullptr);
        if (defer_final_res) {
            dit_pending = {act_slot.x_mid.data(), act_slot.ffn_out.data(), mod_ptr,
                           dit_blocks_[rec.block_idx].adaln_tbl->data.data(), z_nxt};
            has_dit_pending = true;
        } else {
            has_dit_pending = false;
        }
        z_cur = z_nxt;

        if (cached_run_repa_ && is_repa_step) {
            act_repa_in_.resize(static_cast<size_t>(spatial32) * D, ctx_.stream);
            act_repa_up_.resize(static_cast<size_t>(spatial32) * 4 * cfg_.d_dino, ctx_.stream);
            act_repa_shuf_.resize(static_cast<size_t>(spatial16) * cfg_.d_dino, ctx_.stream);
            act_repa_silu_.resize(static_cast<size_t>(spatial16) * cfg_.d_dino, ctx_.stream);
            out.repa_proj.resize(static_cast<size_t>(spatial16) * cfg_.d_dino, ctx_.stream);

            slice_visual_fwd(ctx_, z_cur, act_repa_in_.data(), B, L, N_img, D);
            gemm_linear_fwd(ctx_, act_repa_in_.data(), aux_.repa_up_w->data.data(),
                            aux_.repa_up_b->data.data(), act_repa_up_.data(), spatial32,
                            4 * cfg_.d_dino, D, PrecisionMode::BF16_BASE, wcache);
            pixel_shuffle2_nhwc_fwd(ctx_, act_repa_up_.data(), act_repa_shuf_.data(), B,
                                    cfg_.d_dino, H_32, W_32);
            silu_fwd(ctx_, act_repa_shuf_.data(), act_repa_silu_.data(),
                     static_cast<size_t>(spatial16) * cfg_.d_dino);
            gemm_linear_fwd(ctx_, act_repa_silu_.data(), aux_.repa_out_w->data.data(),
                            aux_.repa_out_b->data.data(), out.repa_proj.data(), spatial16,
                            cfg_.d_dino, cfg_.d_dino, PrecisionMode::BF16_BASE, wcache);
        }
    }

    // Optional DMD2 bottleneck discriminator head on mean-pooled visual tokens
    if (cached_run_disc_) {
        act_disc_pooled_.resize(static_cast<size_t>(B) * D, ctx_.stream);
        out.disc_logit.resize(static_cast<size_t>(B), ctx_.stream);
        dim3 grid(static_cast<unsigned>(B),
                  static_cast<unsigned>(ceil_div(static_cast<size_t>(D), 256ULL)));
        mean_pool_visual_tokens_fwd_kernel<<<grid, 256, 0, ctx_.stream>>>(
            act_z_final_.data(), act_disc_pooled_.data(), B, L, N_img, D);
        UDIT_CUDA_CHECK(cudaGetLastError());
        gemm_linear_fwd(ctx_, act_disc_pooled_.data(), aux_.dmd2_disc_w->data.data(),
                        aux_.dmd2_disc_b->data.data(), out.disc_logit.data(), B, 1, D,
                        PrecisionMode::BF16_BASE, wcache);
    }

    if (stop_after_dit) {
        return;
    }

    // ------------------------------------------------------------------------
    // Stage 6: Upsample (stride 32 -> stride 16) + Skip Fusion
    // ------------------------------------------------------------------------
    act_img_out32_.resize(static_cast<size_t>(spatial32) * D, ctx_.stream);
    act_up_conv_.resize(static_cast<size_t>(spatial32) * 4 * C, ctx_.stream);
    act_up_shuf_.resize(static_cast<size_t>(spatial16) * C, ctx_.stream);
    act_skip_cat_.resize(static_cast<size_t>(spatial16) * 2 * C, ctx_.stream);
    act_skip_norm_.resize(static_cast<size_t>(spatial16) * 2 * C, ctx_.stream);
    act_skip_rstd_.resize(spatial16, ctx_.stream);
    act_skip_out_.resize(static_cast<size_t>(spatial16) * C, ctx_.stream);

    slice_visual_fwd(ctx_, act_z_final_.data(), act_img_out32_.data(), B, L, N_img, D);
    gemm_linear_fwd(ctx_, act_img_out32_.data(), up_conv_w_->data.data(), up_conv_b_->data.data(),
                    act_up_conv_.data(), spatial32, 4 * C, D, cfg_.precision, wcache);
    pixel_shuffle2_nhwc_fwd(ctx_, act_up_conv_.data(), act_up_shuf_.data(), B, C, H_32, W_32);
    concat_channels_nhwc_fwd(ctx_, act_up_shuf_.data(), act_h_enc64_.data(), act_skip_cat_.data(),
                             spatial16, C, C);
    rmsnorm_fwd(ctx_, act_skip_cat_.data(), skip_norm_w_->data.data(), act_skip_norm_.data(),
                save_for_backward ? act_skip_rstd_.data() : nullptr, spatial16, 2 * C);
    gemm_linear_fwd(ctx_, act_skip_norm_.data(), skip_conv_w_->data.data(),
                    skip_conv_b_->data.data(), act_skip_out_.data(), spatial16, C, 2 * C,
                    cfg_.precision, wcache);

    // ------------------------------------------------------------------------
    // Stage 7: Decoder ConvNeXt (8 blocks at stride 16, 64x64 + Teacher taps 3 & 7)
    // ------------------------------------------------------------------------
    act_dec_out_.resize(conv_elems, ctx_.stream);
    if (cfg_.n_dec_conv == 0) {
        act_dec_out_.copy_from_device(act_skip_out_.data(), conv_elems, ctx_.stream);
    } else {
        if (save_for_backward) {
            if (cfg_.grad_checkpoint_convnext) {
                act_dec_conv_inputs_.resize(cfg_.n_dec_conv);
            } else {
                act_dec_conv_.resize(cfg_.n_dec_conv);
            }
        }
        if (cfg_.n_dec_conv > 1) {
            ws_conv_a_.resize(conv_elems, ctx_.stream);
            ws_conv_b_.resize(conv_elems, ctx_.stream);
        }
        const bf16* conv_in_p = act_skip_out_.data();
        for (int i = 0; i < cfg_.n_dec_conv; ++i) {
            bf16* conv_out_p = (i == cfg_.n_dec_conv - 1)
                                   ? act_dec_out_.data()
                                   : ((i % 2 == 0) ? ws_conv_a_.data() : ws_conv_b_.data());
            if (save_for_backward && cfg_.grad_checkpoint_convnext) {
                act_dec_conv_inputs_[i].copy_from_device(conv_in_p, conv_elems, ctx_.stream);
            }
            bool store_full = save_for_backward && !cfg_.grad_checkpoint_convnext;
            ConvNeXtBlockAct& act_slot = store_full ? act_dec_conv_[i] : act_conv_scratch_;
            convnext_block_fwd(dec_conv_[i], conv_in_p, act_adaln_conv_.data(), conv_out_p,
                               act_slot, B, H_16, W_16, store_full);
            conv_in_p = conv_out_p;

            if (cached_run_distill_ && i == cfg_.distill_dec_tap0) {
                act_distill_tap0_.copy_from_device(conv_in_p, conv_elems, ctx_.stream);
                out.feat_proj0.resize(static_cast<size_t>(spatial16) * cfg_.d_teacher, ctx_.stream);
                gemm_linear_fwd(ctx_, act_distill_tap0_.data(), aux_.feat_proj0_w->data.data(),
                                aux_.feat_proj0_b->data.data(), out.feat_proj0.data(), spatial16,
                                cfg_.d_teacher, C, PrecisionMode::BF16_BASE, wcache);
            }
            if (cached_run_distill_ && i == cfg_.distill_dec_tap1) {
                act_distill_tap1_.copy_from_device(conv_in_p, conv_elems, ctx_.stream);
                out.feat_proj1.resize(static_cast<size_t>(spatial16) * cfg_.d_teacher, ctx_.stream);
                gemm_linear_fwd(ctx_, act_distill_tap1_.data(), aux_.feat_proj1_w->data.data(),
                                aux_.feat_proj1_b->data.data(), out.feat_proj1.data(), spatial16,
                                cfg_.d_teacher, C, PrecisionMode::BF16_BASE, wcache);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 8: Output Head (stride 16 -> stride 8)
    // ------------------------------------------------------------------------
    act_out_rstd_.resize(spatial16, ctx_.stream);
    act_out_mod_.resize(conv_elems, ctx_.stream);
    act_out_col_.resize(static_cast<size_t>(spatial16) * C * 9, ctx_.stream);
    act_out_conv_.resize(static_cast<size_t>(spatial16) * C_patch, ctx_.stream);
    out.v_pred.resize(static_cast<size_t>(B) * cfg_.latent_channels * H_8 * W_8, ctx_.stream);

    rmsnorm_adaln_fwd(ctx_, act_dec_out_.data(), out_norm_w_->data.data(), act_adaln_conv_.data(),
                      out_adaln_tbl_->data.data(), 3, 0, 1, act_out_mod_.data(),
                      save_for_backward ? act_out_rstd_.data() : nullptr, B, H_16 * W_16, C);
    im2col_3x3_nhwc(ctx_, act_out_mod_.data(), act_out_col_.data(), B, H_16, W_16, C);
    gemm_linear_fwd(ctx_, act_out_col_.data(), out_conv_w_->data.data(), out_conv_b_->data.data(),
                    act_out_conv_.data(), spatial16, C_patch, C * 9, PrecisionMode::BF16_BASE,
                    wcache);
    pixel_shuffle2_nhwc_to_nchw_fwd(ctx_, act_out_conv_.data(), out.v_pred.data(), B,
                                    cfg_.latent_channels, H_16, W_16);
}

void UDiTModel::backward(const bf16* dv_pred, const bf16* drepa, const bf16* dfeat0,
                         const bf16* dfeat1, const bf16* ddisc, bf16* dx_t_out,
                         bool skip_after_dit) {
    if (cached_B_ <= 0 || cached_L_ <= 0 || cached_H_ <= 0 || cached_W_ <= 0) {
        throw std::runtime_error("UDiTModel::backward() called before forward()");
    }
    if (!skip_after_dit && dv_pred == nullptr) {
        throw std::invalid_argument("UDiTModel::backward() requires non-null dv_pred");
    }
    const int B = cached_B_, L = cached_L_, H = cached_H_, W = cached_W_;
    const int D = cfg_.d_model;
    const int C = cfg_.c_conv;
    const int C_patch = 4 * cfg_.latent_channels;
    const int H_8 = H / 8, W_8 = W / 8;
    const int H_16 = H / 16, W_16 = W / 16;
    const int H_32 = H / 32, W_32 = W / 32;
    const int N_img = H_32 * W_32;
    const int N_tot = L + N_img;
    const int spatial16 = B * H_16 * W_16;
    const int spatial32 = B * N_img;
    const size_t z_elems = static_cast<size_t>(B) * N_tot * D;
    const size_t conv_elems = static_cast<size_t>(spatial16) * C;

    ws_dadaln_dit_.resize(static_cast<size_t>(B) * 6 * D, ctx_.stream);
    ws_dadaln_conv_.resize(static_cast<size_t>(B) * 3 * C, ctx_.stream);
    ws_dadaln_dit_.zero_async(ctx_.stream);
    ws_dadaln_conv_.zero_async(ctx_.stream);

    if (cfg_.looped_dit_v11) {
        for (int it = 0; it < 2; ++it) {
            ws_dadaln_loop_[it].resize(static_cast<size_t>(B) * 6 * D, ctx_.stream);
            ws_dadaln_loop_[it].zero_async(ctx_.stream);
        }
    }

    if (!skip_after_dit) {
        // --------------------------------------------------------------------
        // Stage 8 Backward: Output Head
        // --------------------------------------------------------------------
        ws_bwd_a_.resize(static_cast<size_t>(spatial16) * C_patch, ctx_.stream);
        ws_bwd_col_.resize(static_cast<size_t>(spatial16) * C * 9, ctx_.stream);
        ws_bwd_b_.resize(conv_elems, ctx_.stream);
        ws_conv_a_.resize(conv_elems, ctx_.stream);
        ws_conv_b_.resize(conv_elems, ctx_.stream);

        pixel_shuffle2_nhwc_to_nchw_bwd(ctx_, dv_pred, ws_bwd_a_.data(), B, cfg_.latent_channels,
                                        H_16, W_16);
        gemm_linear_bwd(ctx_, ws_bwd_a_.data(), act_out_col_.data(), out_conv_w_->data.data(),
                        ws_bwd_col_.data(), out_conv_w_->grad.data(), out_conv_b_->grad.data(),
                        spatial16, C_patch, C * 9, PrecisionMode::BF16_BASE, true, false);
        col2im_3x3_nhwc(ctx_, ws_bwd_col_.data(), ws_bwd_b_.data(), B, H_16, W_16, C);
        rmsnorm_adaln_bwd(ctx_, ws_bwd_b_.data(), act_dec_out_.data(), out_norm_w_->data.data(),
                          act_adaln_conv_.data(), out_adaln_tbl_->data.data(), act_out_rstd_.data(),
                          3, 0, 1, ws_conv_a_.data(), out_norm_w_->grad.data(),
                          ws_dadaln_conv_.data(), out_adaln_tbl_->grad.data(), B, H_16 * W_16, C);

        // --------------------------------------------------------------------
        // Stage 7 Backward: Decoder ConvNeXt (7 -> 0) + Teacher feature taps
        // --------------------------------------------------------------------
        bf16* dconv_cur = ws_conv_a_.data();
        bf16* dconv_nxt = ws_conv_b_.data();
        for (int i = cfg_.n_dec_conv - 1; i >= 0; --i) {
            if (cached_run_distill_ && i == cfg_.distill_dec_tap1 && dfeat1 != nullptr) {
                gemm_linear_bwd(ctx_, dfeat1, act_distill_tap1_.data(),
                                aux_.feat_proj1_w->data.data(), dconv_cur,
                                aux_.feat_proj1_w->grad.data(), aux_.feat_proj1_b->grad.data(),
                                spatial16, cfg_.d_teacher, C, PrecisionMode::BF16_BASE, true, true);
            }
            if (cached_run_distill_ && i == cfg_.distill_dec_tap0 && dfeat0 != nullptr) {
                gemm_linear_bwd(ctx_, dfeat0, act_distill_tap0_.data(),
                                aux_.feat_proj0_w->data.data(), dconv_cur,
                                aux_.feat_proj0_w->grad.data(), aux_.feat_proj0_b->grad.data(),
                                spatial16, cfg_.d_teacher, C, PrecisionMode::BF16_BASE, true, true);
            }
            const ConvNeXtBlockAct* act_ptr = nullptr;
            if (cfg_.grad_checkpoint_convnext) {
                convnext_block_fwd(dec_conv_[i], act_dec_conv_inputs_[i].data(),
                                   act_adaln_conv_.data(), nullptr, act_conv_scratch_, B, H_16,
                                   W_16, true);
                act_ptr = &act_conv_scratch_;
            } else {
                act_ptr = &act_dec_conv_[i];
            }
            convnext_block_bwd(dec_conv_[i], dconv_cur, act_adaln_conv_.data(), *act_ptr, dconv_nxt,
                               ws_dadaln_conv_.data(), B, H_16, W_16);
            std::swap(dconv_cur, dconv_nxt);
        }

        // --------------------------------------------------------------------
        // Stage 6 Backward: Skip Fusion + Upsample
        // Note: ws_conv_b_ preserves dh_enc64_skip across Stage 5 (Core DiT)
        // --------------------------------------------------------------------
        ws_bwd_a_.resize(static_cast<size_t>(spatial16) * 2 * C, ctx_.stream);
        ws_bwd_b_.resize(static_cast<size_t>(spatial16) * 2 * C, ctx_.stream);
        gemm_linear_bwd(ctx_, dconv_cur, act_skip_norm_.data(), skip_conv_w_->data.data(),
                        ws_bwd_a_.data(), skip_conv_w_->grad.data(), skip_conv_b_->grad.data(),
                        spatial16, C, 2 * C, cfg_.precision, true, false);
        rmsnorm_bwd(ctx_, ws_bwd_a_.data(), act_skip_cat_.data(), skip_norm_w_->data.data(),
                    act_skip_rstd_.data(), ws_bwd_b_.data(), skip_norm_w_->grad.data(), spatial16,
                    2 * C);
        // Split into dup_shuf (ws_conv_a_) and dh_enc64_skip (ws_conv_b_)
        concat_channels_nhwc_bwd(ctx_, ws_bwd_b_.data(), ws_conv_a_.data(), ws_conv_b_.data(),
                                 spatial16, C, C);
        ws_bwd_a_.resize(static_cast<size_t>(spatial32) * 4 * C, ctx_.stream);
        ws_bwd_b_.resize(static_cast<size_t>(spatial32) * D, ctx_.stream);
        pixel_shuffle2_nhwc_bwd(ctx_, ws_conv_a_.data(), ws_bwd_a_.data(), B, C, H_32, W_32);
        gemm_linear_bwd(ctx_, ws_bwd_a_.data(), act_img_out32_.data(), up_conv_w_->data.data(),
                        ws_bwd_b_.data(), up_conv_w_->grad.data(), up_conv_b_->grad.data(),
                        spatial32, 4 * C, D, cfg_.precision, true, false);
    }

    // ------------------------------------------------------------------------
    // Stage 5 Backward: Core Single-Stream DiT (with recompute checkpointing + U-Skips)
    // ------------------------------------------------------------------------
    ws_dit_a_.resize(z_elems, ctx_.stream);
    ws_dit_b_.resize(z_elems, ctx_.stream);
    bf16* dz_cur = ws_dit_a_.data();
    bf16* dz_nxt = ws_dit_b_.data();
    ws_dit_a_.zero_async(ctx_.stream);

    if (!skip_after_dit) {
        slice_visual_bwd_add(ctx_, ws_bwd_b_.data(), dz_cur, B, L, N_img, D);
    }

    if (cached_run_disc_ && ddisc != nullptr) {
        ws_bwd_a_.resize(static_cast<size_t>(B) * D, ctx_.stream);
        gemm_linear_bwd(ctx_, ddisc, act_disc_pooled_.data(), aux_.dmd2_disc_w->data.data(),
                        ws_bwd_a_.data(), aux_.dmd2_disc_w->grad.data(),
                        aux_.dmd2_disc_b->grad.data(), B, 1, D, PrecisionMode::BF16_BASE, true,
                        false);
        size_t vis_elems = static_cast<size_t>(B) * N_img * D;
        mean_pool_visual_tokens_bwd_add_kernel<<<static_cast<int>(ceil_div(vis_elems, 256ULL)), 256,
                                                 0, ctx_.stream>>>(
            ws_bwd_a_.data(), dz_cur, B, L, N_img, D);
        UDIT_CUDA_CHECK(cudaGetLastError());
    }

    const int half = cfg_.n_dit_blocks / 2;
    ws_duskip_accum_.resize(half);
    for (int i = 0; i < half; ++i) {
        if (!cfg_.looped_dit_v11 || i < cfg_.loop_start_block) {
            ws_duskip_accum_[i].resize(z_elems, ctx_.stream);
            ws_duskip_accum_[i].zero_async(ctx_.stream);
        }
    }

    for (int s = static_cast<int>(dit_schedule_.size()) - 1; s >= 0; --s) {
        const auto& rec = dit_schedule_[s];

        // Add REPA gradient if this step emitted the REPA tap
        bool is_repa_step = (rec.block_idx == cfg_.repa_tap_block) &&
                            (!cfg_.looped_dit_v11 || rec.loop_iter == 1 ||
                             cfg_.repa_tap_block < cfg_.loop_start_block ||
                             cfg_.repa_tap_block > cfg_.loop_end_block);
        if (cached_run_repa_ && is_repa_step && drepa != nullptr) {
            ws_bwd_a_.resize(static_cast<size_t>(spatial16) * cfg_.d_dino, ctx_.stream);
            ws_bwd_b_.resize(static_cast<size_t>(spatial16) * cfg_.d_dino, ctx_.stream);
            ws_bwd_c_.resize(static_cast<size_t>(spatial32) * 4 * cfg_.d_dino, ctx_.stream);

            gemm_linear_bwd(ctx_, drepa, act_repa_silu_.data(), aux_.repa_out_w->data.data(),
                            ws_bwd_a_.data(), aux_.repa_out_w->grad.data(),
                            aux_.repa_out_b->grad.data(), spatial16, cfg_.d_dino, cfg_.d_dino,
                            PrecisionMode::BF16_BASE, true, false);
            silu_bwd(ctx_, ws_bwd_a_.data(), act_repa_shuf_.data(), ws_bwd_b_.data(),
                     static_cast<size_t>(spatial16) * cfg_.d_dino);
            pixel_shuffle2_nhwc_bwd(ctx_, ws_bwd_b_.data(), ws_bwd_c_.data(), B, cfg_.d_dino, H_32,
                                    W_32);
            ws_bwd_a_.resize(static_cast<size_t>(spatial32) * D, ctx_.stream);
            gemm_linear_bwd(ctx_, ws_bwd_c_.data(), act_repa_in_.data(),
                            aux_.repa_up_w->data.data(), ws_bwd_a_.data(),
                            aux_.repa_up_w->grad.data(), aux_.repa_up_b->grad.data(), spatial32,
                            4 * cfg_.d_dino, D, PrecisionMode::BF16_BASE, true, false);
            slice_visual_bwd_add(ctx_, ws_bwd_a_.data(), dz_cur, B, L, N_img, D);
        }

        // Add U-skip incoming gradient if this block saved an encoder skip
        if (rec.block_idx < half && (!cfg_.looped_dit_v11 || rec.block_idx < cfg_.loop_start_block)) {
            add_inplace_bf16(ctx_, dz_cur, ws_duskip_accum_[rec.block_idx].data(), z_elems);
        }

        const bf16* mod_ptr =
            (rec.loop_iter >= 0) ? act_adaln_dit_loop_[rec.loop_iter].data() : act_adaln_dit_.data();
        bf16* dmod_ptr = (rec.loop_iter >= 0) ? ws_dadaln_loop_[rec.loop_iter].data()
                                              : ws_dadaln_dit_.data();

        const TransformerBlockAct* act_ptr = nullptr;
        if (cfg_.grad_checkpoint_dit) {
            transformer_block_fwd(dit_blocks_[rec.block_idx], act_dit_inputs_[s].data(), mod_ptr,
                                  cached_mask_, nullptr, act_dit_scratch_, B, L, H_32, W_32, false,
                                  true, rope_cos_sin_dit_.data(), /*skip_final_residual=*/true);
            act_ptr = &act_dit_scratch_;
        } else {
            act_ptr = &act_dit_full_[s];
        }

        transformer_block_bwd(dit_blocks_[rec.block_idx], dz_cur, mod_ptr, cached_mask_, *act_ptr,
                              dz_nxt, dmod_ptr, B, L, H_32, W_32, false, rope_cos_sin_dit_.data());

        if (rec.uskip_src_idx >= 0) {
            uskip_add_bwd(ctx_, dz_nxt, act_uskip_saved_[rec.uskip_src_idx].data(),
                          uskip_gates_[rec.uskip_src_idx]->data.data(), dz_cur,
                          ws_duskip_accum_[rec.uskip_src_idx].data(),
                          uskip_gates_[rec.uskip_src_idx]->grad.data(), B, L, N_img, D,
                          cfg_.uskip_visual_only);
        } else {
            std::swap(dz_cur, dz_nxt);
        }
    }

    // ------------------------------------------------------------------------
    // Split dz_0 -> dtxt_refined and dh_img_in
    // ------------------------------------------------------------------------
    const size_t txt_elems = static_cast<size_t>(B) * L * D;
    ws_txt_a_.resize(txt_elems, ctx_.stream);
    ws_txt_b_.resize(txt_elems, ctx_.stream);
    ws_bwd_a_.resize(static_cast<size_t>(spatial32) * D, ctx_.stream);
    concat_seq_bwd(ctx_, dz_cur, ws_txt_a_.data(), ws_bwd_a_.data(), B, L, N_img, D);

    // ------------------------------------------------------------------------
    // Stage 4 -> 3 -> 2 Backward: Downsample, Encoder ConvNeXt, Input Stem
    // ------------------------------------------------------------------------
    ws_bwd_b_.resize(static_cast<size_t>(spatial32) * 4 * C, ctx_.stream);
    gemm_linear_bwd(ctx_, ws_bwd_a_.data(), act_down_patches_.data(), down_conv_w_->data.data(),
                    ws_bwd_b_.data(), down_conv_w_->grad.data(), down_conv_b_->grad.data(),
                    spatial32, D, 4 * C, PrecisionMode::BF16_BASE, true, false);
    ws_conv_a_.resize(conv_elems, ctx_.stream);
    ws_conv_b_.resize(conv_elems, ctx_.stream);
    patch2x2_unfold_nhwc(ctx_, ws_bwd_b_.data(), ws_conv_a_.data(), B, H_16, W_16, C);
    if (!skip_after_dit) {
        // ws_conv_b_ still holds dh_enc64_skip from Stage 6
        add_inplace_bf16(ctx_, ws_conv_a_.data(), ws_conv_b_.data(), conv_elems);
    }

    bf16* dconv_cur = ws_conv_a_.data();
    bf16* dconv_nxt = ws_conv_b_.data();
    for (int i = cfg_.n_enc_conv - 1; i >= 0; --i) {
        const ConvNeXtBlockAct* act_ptr = nullptr;
        if (cfg_.grad_checkpoint_convnext) {
            convnext_block_fwd(enc_conv_[i], act_enc_conv_inputs_[i].data(), act_adaln_conv_.data(),
                               nullptr, act_conv_scratch_, B, H_16, W_16, true);
            act_ptr = &act_conv_scratch_;
        } else {
            act_ptr = &act_enc_conv_[i];
        }
        convnext_block_bwd(enc_conv_[i], dconv_cur, act_adaln_conv_.data(), *act_ptr, dconv_nxt,
                           ws_dadaln_conv_.data(), B, H_16, W_16);
        std::swap(dconv_cur, dconv_nxt);
    }

    if (dx_t_out != nullptr) {
        ws_bwd_col_.resize(static_cast<size_t>(spatial16) * C_patch * 9, ctx_.stream);
    }
    gemm_linear_bwd(ctx_, dconv_cur, act_stem_col_.data(), stem_conv_w_->data.data(),
                    dx_t_out ? ws_bwd_col_.data() : nullptr, stem_conv_w_->grad.data(),
                    stem_conv_b_->grad.data(), spatial16, C, C_patch * 9, PrecisionMode::BF16_BASE,
                    true, false);
    if (dx_t_out != nullptr) {
        ws_bwd_a_.resize(static_cast<size_t>(spatial16) * C_patch, ctx_.stream);
        col2im_3x3_nhwc(ctx_, ws_bwd_col_.data(), ws_bwd_a_.data(), B, H_16, W_16, C_patch);
        pixel_unshuffle2_nchw_to_nhwc_bwd(ctx_, ws_bwd_a_.data(), dx_t_out, B,
                                          cfg_.latent_channels, H_8, W_8);
    }

    // ------------------------------------------------------------------------
    // Stage 1 Backward: Text Refiner + Global Conditioning + Text Pooler + Text Proj
    // ------------------------------------------------------------------------
    bf16* dtxt_cur = ws_txt_a_.data();
    bf16* dtxt_nxt = ws_txt_b_.data();
    for (int i = cfg_.n_text_refiner - 1; i >= 0; --i) {
        transformer_block_bwd(text_refiner_[i], dtxt_cur, act_adaln_dit_.data(), cached_mask_,
                              act_refiner_[i], dtxt_nxt, ws_dadaln_dit_.data(), B, L, 0, 0, true,
                              rope_cos_sin_txt_.data());
        std::swap(dtxt_cur, dtxt_nxt);
    }

    // Global Conditioning backward (ws_bwd_c_ holds de)
    const size_t bd_elems = static_cast<size_t>(B) * D;
    ws_bwd_a_.resize(bd_elems, ctx_.stream);
    ws_bwd_b_.resize(bd_elems, ctx_.stream);
    ws_bwd_c_.resize(bd_elems, ctx_.stream);

    gemm_linear_bwd(ctx_, ws_dadaln_dit_.data(), act_e_silu_.data(), adaln_dit_w_->data.data(),
                    ws_bwd_a_.data(), adaln_dit_w_->grad.data(), nullptr, B, 6 * D, D,
                    PrecisionMode::BF16_BASE, true, false);
    gemm_linear_bwd(ctx_, ws_dadaln_conv_.data(), act_e_silu_.data(), adaln_conv_w_->data.data(),
                    ws_bwd_b_.data(), adaln_conv_w_->grad.data(), nullptr, B, 3 * C, D,
                    PrecisionMode::BF16_BASE, true, false);
    add_inplace_bf16(ctx_, ws_bwd_a_.data(), ws_bwd_b_.data(), bd_elems);
    silu_bwd(ctx_, ws_bwd_a_.data(), act_e_.data(), ws_bwd_c_.data(), bd_elems);

    if (cfg_.looped_dit_v11) {
        int blk_d = static_cast<int>(ceil_div(static_cast<size_t>(D), 256ULL));
        for (int it = 0; it < 2; ++it) {
            gemm_linear_bwd(ctx_, ws_dadaln_loop_[it].data(), act_e_loop_silu_[it].data(),
                            adaln_dit_w_->data.data(), ws_bwd_a_.data(), adaln_dit_w_->grad.data(),
                            nullptr, B, 6 * D, D, PrecisionMode::BF16_BASE, true, false);
            silu_bwd(ctx_, ws_bwd_a_.data(), act_e_loop_[it].data(), ws_bwd_b_.data(), bd_elems);
            add_inplace_bf16(ctx_, ws_bwd_c_.data(), ws_bwd_b_.data(), bd_elems);
            reduce_rows_add_bf16_kernel<<<blk_d, 256, 0, ctx_.stream>>>(
                ws_bwd_b_.data(), iter_emb_->grad.data() + static_cast<size_t>(it) * D, B, D);
            UDIT_CUDA_CHECK(cudaGetLastError());
        }
    }

    // Time MLP backward (reads de = ws_bwd_c_)
    gemm_linear_bwd(ctx_, ws_bwd_c_.data(), act_t_silu_.data(), time_fc2_w_->data.data(),
                    ws_bwd_a_.data(), time_fc2_w_->grad.data(), time_fc2_b_->grad.data(), B, D, D,
                    PrecisionMode::BF16_BASE, true, false);
    silu_bwd(ctx_, ws_bwd_a_.data(), act_t_fc1_.data(), ws_bwd_b_.data(), bd_elems);
    gemm_linear_bwd(ctx_, ws_bwd_b_.data(), act_t_sin_.data(), time_fc1_w_->data.data(), nullptr,
                    time_fc1_w_->grad.data(), time_fc1_b_->grad.data(), B, D, cfg_.time_sin_dim,
                    PrecisionMode::BF16_BASE, true, false);

    // Pool MLP + Text Pooler backward (reads de = ws_bwd_c_)
    gemm_linear_bwd(ctx_, ws_bwd_c_.data(), act_pool_silu_.data(), pool_fc_w_->data.data(),
                    ws_bwd_a_.data(), pool_fc_w_->grad.data(), pool_fc_b_->grad.data(), B, D, D,
                    PrecisionMode::BF16_BASE, true, false);
    silu_bwd(ctx_, ws_bwd_a_.data(), act_c_pool_.data(), ws_bwd_b_.data(), bd_elems);
    gemm_linear_bwd(ctx_, ws_bwd_b_.data(), act_pool_weighted_.data(), txt_pool_out_w_->data.data(),
                    ws_bwd_a_.data(), txt_pool_out_w_->grad.data(), txt_pool_out_b_->grad.data(), B,
                    D, D, PrecisionMode::BF16_BASE, true, false);

    ws_bwd_b_.resize(txt_elems, ctx_.stream);
    ws_bwd_c_.resize(static_cast<size_t>(B) * L * cfg_.n_heads, ctx_.stream);
    masked_attn_pool_bwd(ctx_, ws_bwd_a_.data(), act_pool_norm_.data(), act_pool_weights_.data(),
                         cached_mask_, ws_bwd_b_.data(), ws_bwd_c_.data(), B, L, cfg_.n_heads,
                         cfg_.d_head);
    gemm_linear_bwd(ctx_, ws_bwd_c_.data(), act_pool_norm_.data(), txt_pool_score_w_->data.data(),
                    ws_bwd_b_.data(), txt_pool_score_w_->grad.data(), nullptr, B * L, cfg_.n_heads,
                    D, PrecisionMode::BF16_BASE, true, true);
    ws_bwd_a_.resize(txt_elems, ctx_.stream);
    rmsnorm_bwd(ctx_, ws_bwd_b_.data(), act_txt_proj_.data(), txt_pool_norm_->data.data(),
                act_pool_rstd_.data(), ws_bwd_a_.data(), txt_pool_norm_->grad.data(), B * L, D);
    add_inplace_bf16(ctx_, dtxt_cur, ws_bwd_a_.data(), txt_elems);

    // Text Projector backward
    const size_t txt_in_elems = static_cast<size_t>(B) * L * cfg_.d_txt;
    ws_bwd_a_.resize(txt_in_elems, ctx_.stream);
    ws_bwd_b_.resize(txt_in_elems, ctx_.stream);
    gemm_linear_bwd(ctx_, dtxt_cur, act_txt_norm_.data(), txt_proj_w_->data.data(),
                    ws_bwd_a_.data(), txt_proj_w_->grad.data(), txt_proj_b_->grad.data(), B * L, D,
                    cfg_.d_txt, PrecisionMode::BF16_BASE, true, false);
    rmsnorm_bwd(ctx_, ws_bwd_a_.data(), cached_txt_in_, txt_proj_norm_->data.data(),
                act_txt_rstd_.data(), ws_bwd_b_.data(), txt_proj_norm_->grad.data(), B * L,
                cfg_.d_txt);
}

void UDiTModel::launch_async_cpu_ema(float effective_decay) {
    wait_cpu_ema();

    struct EmaSlice {
        float* dst;
        size_t offset;
        size_t numel;
    };

    size_t total_elems = 0;
    std::vector<EmaSlice> slices;
    slices.reserve(params_.size());
    for (auto& up : params_) {
        ParamTensor& p = *up;
        if (p.group == ModuleGroup::AUX_TRAIN_HEADS || p.ema_cpu.empty()) continue;
        slices.push_back({p.ema_cpu.data(), total_elems, p.numel});
        total_elems += p.numel;
    }
    if (total_elems == 0) return;

    ema_cpu_staging_.resize(total_elems);
    if (!ema_copy_event_) {
        UDIT_CUDA_CHECK(cudaEventCreateWithFlags(&ema_copy_event_, cudaEventDisableTiming));
    }

    // Order copy_stream after optimizer updates on compute stream, then D2H BF16 weights
    bool queued_dma = false;
    try {
        UDIT_CUDA_CHECK(cudaEventRecord(ema_copy_event_, ctx_.stream));
        UDIT_CUDA_CHECK(cudaStreamWaitEvent(ctx_.copy_stream, ema_copy_event_, 0));

        size_t offset = 0;
        for (auto& up : params_) {
            ParamTensor& p = *up;
            if (p.group == ModuleGroup::AUX_TRAIN_HEADS || p.ema_cpu.empty()) continue;
            UDIT_CUDA_CHECK(cudaMemcpyAsync(ema_cpu_staging_.data() + offset, p.data.data(),
                                            p.numel * sizeof(bf16), cudaMemcpyDeviceToHost,
                                            ctx_.copy_stream));
            queued_dma = true;
            offset += p.numel;
        }
        UDIT_CUDA_CHECK(cudaEventRecord(ema_copy_event_, ctx_.copy_stream));

        const uint16_t* staging_u16 = reinterpret_cast<const uint16_t*>(ema_cpu_staging_.data());
        cudaEvent_t ev = ema_copy_event_;
        int dev_id = ctx_.device_id;
        float decay = effective_decay;
        float one_minus = 1.0f - decay;
        std::string* err_out = &ema_cpu_error_;
        ema_cpu_error_.clear();

        ema_cpu_thread_ = std::thread([slices = std::move(slices), total_elems, staging_u16, ev,
                                       dev_id, decay, one_minus, err_out]() {
            try {
                cudaError_t dev_err = cudaSetDevice(dev_id);
                if (dev_err != cudaSuccess) {
                    *err_out = std::string("CPU EMA worker cudaSetDevice failed: ") +
                               cudaGetErrorString(dev_err);
                    return;
                }
                cudaError_t ev_err = cudaEventSynchronize(ev);
                if (ev_err != cudaSuccess) {
                    *err_out = std::string("CPU EMA worker cudaEventSynchronize failed: ") +
                               cudaGetErrorString(ev_err);
                    return;
                }

                auto worker_fn = [&](size_t chunk_start, size_t chunk_end) {
                    for (const auto& sl : slices) {
                        size_t sl_end = sl.offset + sl.numel;
                        if (sl_end <= chunk_start) continue;
                        if (sl.offset >= chunk_end) break;
                        size_t lo = std::max(chunk_start, sl.offset);
                        size_t hi = std::min(chunk_end, sl_end);
                        float* dst = sl.dst + (lo - sl.offset);
                        const uint16_t* src = staging_u16 + lo;
                        size_t cnt = hi - lo;
                        for (size_t i = 0; i < cnt; ++i) {
                            dst[i] = decay * dst[i] + one_minus * host_bf16_bits_to_f32(src[i]);
                        }
                    }
                };

                const size_t n_threads = (total_elems >= 262144ULL) ? 4ULL : 1ULL;
                if (n_threads == 1ULL) {
                    worker_fn(0, total_elems);
                } else {
                    std::thread workers[3];
                    size_t started = 0;
                    for (size_t t = 0; t < n_threads - 1; ++t) {
                        size_t cs = (total_elems * t) / n_threads;
                        size_t ce = (total_elems * (t + 1)) / n_threads;
                        try {
                            workers[t] = std::thread(worker_fn, cs, ce);
                            ++started;
                        } catch (...) {
                            // Fall back to executing this and remaining chunks inline.
                            worker_fn(cs, total_elems);
                            for (size_t j = 0; j < started; ++j) {
                                if (workers[j].joinable()) workers[j].join();
                            }
                            return;
                        }
                    }
                    worker_fn((total_elems * (n_threads - 1)) / n_threads, total_elems);
                    for (size_t t = 0; t < started; ++t) {
                        if (workers[t].joinable()) workers[t].join();
                    }
                }
            } catch (const std::exception& e) {
                *err_out = std::string("CPU EMA worker exception: ") + e.what();
            } catch (...) {
                *err_out = "CPU EMA worker unknown exception";
            }
        });
    } catch (...) {
        if (queued_dma && ctx_.copy_stream) {
            (void)cudaStreamSynchronize(ctx_.copy_stream);
        }
        throw;
    }
}

float UDiTModel::optimizer_step(int step_idx, float inv_accum_scale, bool sync_metrics) {
    if (!has_train_state_) {
        throw std::runtime_error("Cannot call optimizer_step() on inference-only model");
    }
    wait_cpu_ema();

    int step = std::max(1, step_idx);

    // 1. Global gradient L2 norm on GPU (single multi-tensor launch, zero sync)
    float* d_norm_sq = ctx_.grad_norm_sq_ptr();
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), ctx_.stream));
    if (!d_grad_spans_.empty()) {
        accumulate_grad_norm_sq_multi_dev_cuda(
            ctx_, d_grad_spans_.data(), static_cast<int>(d_grad_spans_.size()), d_norm_sq);
    }

    // 2. Compute clip scale on GPU (eliminates mid-optimizer host sync stall)
    compute_grad_clip_scale_cuda(ctx_, d_norm_sq, cfg_.grad_clip_norm, inv_accum_scale,
                                 ctx_.grad_scale_ptr());
    if (sync_metrics) {
        UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx_.h_pinned_scalars[7], d_norm_sq, sizeof(float),
                                        cudaMemcpyDeviceToHost, ctx_.stream));
    }

    // 3. Multi-tensor AdamW step (1 kernel launch for all AdamW params)
    if (!d_adamw_descs_.empty()) {
        adamw_step_multi_cuda(ctx_, d_adamw_descs_.data(), static_cast<int>(d_adamw_descs_.size()),
                              cfg_.adamw_lr, cfg_.adamw_beta1, cfg_.adamw_beta2, 1e-8f, step,
                              ctx_.grad_scale_ptr());
    }

    // 4. Batched Muon NS-5 per shape bucket (zero per-step H2D uploads)
    for (const auto& b : d_muon_buckets_) {
        muon_ns5_batched_group_dev_cuda(ctx_, b.d_slices.data(), b.num_slices, b.rows, b.cols,
                                        cfg_.muon_lr, cfg_.muon_momentum, cfg_.muon_ns_steps,
                                        ctx_.grad_scale_ptr());
    }

    // 5. EMA shadow weight update (GPU multi-tensor or async overlapped pinned CPU thread)
    if (cfg_.enable_ema) {
        float target_ema = std::min(
            cfg_.ema_decay_max,
            cfg_.ema_decay_min + (cfg_.ema_decay_max - cfg_.ema_decay_min) *
                                     std::min(1.0f, static_cast<float>(step) / 10000.0f));
        float ema_warmup = static_cast<float>(1 + step) / static_cast<float>(10 + step);
        float ema_decay = std::min(target_ema, ema_warmup);

        ema_steps_since_update_ += 1;
        int update_every = std::max(1, cfg_.ema_update_every);
        if (step == 1 || ema_steps_since_update_ >= update_every) {
            float eff_decay =
                std::pow(ema_decay, static_cast<float>(ema_steps_since_update_));
            ema_steps_since_update_ = 0;
            if (cfg_.ema_on_cpu) {
                launch_async_cpu_ema(eff_decay);
            } else if (!d_ema_spans_.empty()) {
                ema_update_multi_dev_cuda(ctx_, d_ema_spans_.data(),
                                          static_cast<int>(d_ema_spans_.size()), eff_decay);
            }
        }
    }

    txt_cache_valid_ = false;
    rope_dit_cache_valid_ = false;
    ++model_graph_epoch_;
    if (sync_metrics) {
        ctx_.sync();
        return std::sqrt(ctx_.h_pinned_scalars[7]) * inv_accum_scale;
    }
    return 0.0f;
}

void UDiTModel::save_checkpoint(const std::string& path, bool use_ema, bool include_aux) const {
    const_cast<UDiTModel*>(this)->wait_cpu_ema();

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open checkpoint for writing: " + path);

    std::string cfg_json = cfg_.to_json();
    uint64_t magic = UDIT_CKPT_MAGIC;
    uint32_t ver = UDIT_CKPT_VERSION;
    uint32_t cfg_len = static_cast<uint32_t>(cfg_json.size());

    std::vector<const ParamTensor*> to_save;
    for (const auto& up : params_) {
        if (!include_aux && up->group == ModuleGroup::AUX_TRAIN_HEADS) continue;
        to_save.push_back(up.get());
    }
    uint32_t num_tensors = static_cast<uint32_t>(to_save.size());

    f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    f.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    f.write(reinterpret_cast<const char*>(&cfg_len), sizeof(cfg_len));
    f.write(reinterpret_cast<const char*>(&num_tensors), sizeof(num_tensors));
    f.write(cfg_json.data(), cfg_len);

    std::vector<bf16> host_bf16;
    for (const auto* p : to_save) {
        uint32_t name_len = static_cast<uint32_t>(p->name.size());
        uint32_t ndim = static_cast<uint32_t>(p->shape.size());
        f.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        f.write(p->name.data(), name_len);
        f.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
        f.write(reinterpret_cast<const char*>(p->shape.data()), ndim * sizeof(int64_t));

        host_bf16.resize(p->numel);
        if (use_ema && cfg_.enable_ema && p->group != ModuleGroup::AUX_TRAIN_HEADS) {
            if (cfg_.ema_on_cpu && !p->ema_cpu.empty()) {
                for (size_t i = 0; i < p->numel; ++i) host_bf16[i] = f32_to_bf16(p->ema_cpu[i]);
            } else if (!p->ema_gpu.empty()) {
                p->ema_gpu.copy_to_host(host_bf16.data(), p->numel, ctx_.stream);
                ctx_.sync();
            } else {
                p->data.copy_to_host(host_bf16.data(), p->numel, ctx_.stream);
                ctx_.sync();
            }
        } else {
            p->data.copy_to_host(host_bf16.data(), p->numel, ctx_.stream);
            ctx_.sync();
        }
        f.write(reinterpret_cast<const char*>(host_bf16.data()), p->numel * sizeof(bf16));
        if (!f) {
            throw std::runtime_error("I/O error writing tensor " + p->name + " to checkpoint: " +
                                     path);
        }
    }
    f.flush();
    if (!f) {
        throw std::runtime_error("I/O error flushing checkpoint: " + path);
    }
}

void UDiTModel::load_checkpoint(const std::string& path) {
    wait_cpu_ema();

    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open checkpoint for reading: " + path);

    auto read_exact = [&](void* dst, size_t nbytes, const char* what) {
        if (nbytes == 0) return;
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(nbytes));
        if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
            throw std::runtime_error(std::string("Truncated or unreadable .udit checkpoint (") +
                                     what + "): " + path);
        }
    };

    uint64_t magic = 0;
    uint32_t ver = 0, cfg_len = 0, num_tensors = 0;
    read_exact(&magic, sizeof(magic), "magic");
    read_exact(&ver, sizeof(ver), "version");
    read_exact(&cfg_len, sizeof(cfg_len), "cfg_len");
    read_exact(&num_tensors, sizeof(num_tensors), "num_tensors");
    if (magic != UDIT_CKPT_MAGIC || ver != UDIT_CKPT_VERSION) {
        throw std::runtime_error("Invalid .udit checkpoint magic or version: " + path);
    }
    if (cfg_len > 16U * 1024U * 1024U) {
        throw std::runtime_error("Checkpoint config header exceeds 16 MiB limit: " + path);
    }
    std::string cfg_json(cfg_len, '\0');
    read_exact(cfg_json.data(), cfg_len, "config_json");

    std::unordered_map<std::string, ParamTensor*> by_name;
    for (auto& up : params_) by_name[up->name] = up.get();

    std::vector<bf16> host_bf16;
    std::vector<float> host_f32;
    for (uint32_t t = 0; t < num_tensors; ++t) {
        uint32_t name_len = 0, ndim = 0;
        read_exact(&name_len, sizeof(name_len), "name_len");
        if (name_len == 0 || name_len > 4096U) {
            throw std::runtime_error("Invalid tensor name length in checkpoint: " + path);
        }
        std::string name(name_len, '\0');
        read_exact(name.data(), name_len, "name");
        read_exact(&ndim, sizeof(ndim), "ndim");
        if (ndim > 8U) {
            throw std::runtime_error("Invalid tensor rank (>8) for " + name + " in " + path);
        }
        std::vector<int64_t> shape(ndim);
        read_exact(shape.data(), static_cast<size_t>(ndim) * sizeof(int64_t), "shape");

        size_t numel = 1;
        for (auto d : shape) {
            if (d <= 0) {
                throw std::runtime_error("Non-positive dimension in checkpoint tensor " + name);
            }
            size_t ud = static_cast<size_t>(d);
            if (numel > (std::numeric_limits<size_t>::max() / sizeof(bf16)) / ud) {
                throw std::runtime_error("Element count overflow in checkpoint tensor " + name);
            }
            numel *= ud;
        }
        host_bf16.resize(numel);
        read_exact(host_bf16.data(), numel * sizeof(bf16), "tensor_data");

        auto it = by_name.find(name);
        if (it == by_name.end()) continue;
        ParamTensor* p = it->second;
        if (p->numel != numel) {
            throw std::runtime_error("Shape mismatch loading tensor " + name);
        }
        p->data.copy_from_host(host_bf16.data(), numel, ctx_.stream);
        if (has_train_state_) {
            host_f32.resize(numel);
            for (size_t i = 0; i < numel; ++i) host_f32[i] = bf16_to_f32(host_bf16[i]);
            p->master.copy_from_host(host_f32.data(), numel, ctx_.stream);
            if (cfg_.enable_ema && p->group != ModuleGroup::AUX_TRAIN_HEADS) {
                if (cfg_.ema_on_cpu) {
                    p->ema_cpu = host_f32;
                } else {
                    p->ema_gpu.copy_from_host(host_bf16.data(), numel, ctx_.stream);
                }
            }
        }
    }

    ema_steps_since_update_ = 0;
    txt_cache_valid_ = false;
    rope_dit_cache_valid_ = false;
    evict_weight_cache();
    ctx_.sync();
}

}  // namespace udit
