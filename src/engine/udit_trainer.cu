/**
 * @file udit_trainer.cu
 * @brief Stage 1-4 training/distillation loops (RF+REPA, FLUX.2-klein-4B velocity+64x64 feat
 *        distillation, DMD2 4-NFE + TTUR critic + GAN), batched-CFG Euler RF sampler,
 *        and mmap + double-buffered pinned-async .uditshard dataset reader.
 */

#include "udit_ops_train.h"
#include "udit_kernels.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace udit {

namespace {

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, bf16* __restrict__ dst,
                                   size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void fill_f32_kernel(float* __restrict__ dst, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void fill_f32_from_sched_kernel(float* __restrict__ dst,
                                           const float* __restrict__ sched,
                                           const int* __restrict__ step_idx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = sched[*step_idx];
}

__global__ void euler_rf_step_from_sched_kernel(bf16* __restrict__ x_t,
                                                const bf16* __restrict__ v_pred,
                                                const float* __restrict__ dt_sched,
                                                const int* __restrict__ step_idx, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float dt = dt_sched[*step_idx];
    bool aligned = ((reinterpret_cast<uintptr_t>(x_t) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(v_pred) & 15ULL) == 0ULL);
    if (aligned) {
        size_t n_vec = n >> 3;
        uint4* xv_ptr = reinterpret_cast<uint4*>(x_t);
        const uint4* vv_ptr = reinterpret_cast<const uint4*>(v_pred);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 xv = xv_ptr[i];
            uint4 vv = vv_ptr[i];
            __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&xv);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __bfloat1622float2(xp[k]);
                float2 fv = __bfloat1622float2(vp[k]);
                xp[k] = __floats2bfloat162_rn(fx.x - dt * fv.x, fx.y - dt * fv.y);
            }
            xv_ptr[i] = xv;
        }
        size_t tail_base = n_vec << 3;
        for (size_t i = tail_base + tid; i < n; i += stride) {
            x_t[i] = __float2bfloat16(__bfloat162float(x_t[i]) - dt * __bfloat162float(v_pred[i]));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            x_t[i] = __float2bfloat16(__bfloat162float(x_t[i]) - dt * __bfloat162float(v_pred[i]));
        }
    }
}

__global__ void advance_step_idx_kernel(int* __restrict__ step_idx) { *step_idx += 1; }

inline void launch_euler_rf_step_from_sched(CudaContext& ctx, bf16* x_t, const bf16* v_pred,
                                            const float* dt_sched, const int* step_idx, size_t n) {
    if (n == 0) return;
    size_t n_vec = (n + 7ULL) >> 3;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
    if (blocks < 1) blocks = 1;
    euler_rf_step_from_sched_kernel<<<blocks, 256, 0, ctx.stream>>>(x_t, v_pred, dt_sched,
                                                                    step_idx, n);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

__global__ void apply_cfg_dropout_mask_kernel(const uint8_t* __restrict__ src_mask,
                                              uint8_t* __restrict__ dst_mask, int B, int L,
                                              float drop_prob, uint64_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * L;
    if (idx >= total) return;
    int b = idx / L;
    // Deterministic per-(seed, sample) splitmix64 hash in [0, 1)
    uint64_t h = seed + static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    h = h ^ (h >> 31);
    float u = static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
    if (u < drop_prob) {
        dst_mask[idx] = 0;
    } else {
        dst_mask[idx] = (src_mask != nullptr) ? src_mask[idx] : 1;
    }
}

__global__ void logistic_gan_loss_kernel(const bf16* __restrict__ logits, bf16* __restrict__ dlogit,
                                         int B, float target_sign, float weight,
                                         float* __restrict__ loss_sum) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    // Softplus(-target_sign * logit), target_sign = +1 for real / gen-fool, -1 for fake
    float x = __bfloat162float(logits[b]);
    float z = -target_sign * x;
    float loss = (z > 20.0f) ? z : log1pf(expf(z));
    float sig = 1.0f / (1.0f + expf(-z));
    float grad = (-target_sign * sig) * (weight / static_cast<float>(B));
    dlogit[b] = __float2bfloat16(grad);
    atomicAdd(loss_sum, loss / static_cast<float>(B));
}

__global__ void scale_bf16_kernel(const bf16* __restrict__ src, bf16* __restrict__ dst, float s,
                                  size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(src[i]) * s);
}

/**
 * @brief Exact DMD2 GAN chain rule:
 *        dv_pred[b, i] += dx_t_gan[b, i] * (-(1.0f - t_dmd[b]) * t_k)
 */
__global__ void scale_add_gan_grad_kernel(const bf16* __restrict__ dx_t_gan,
                                          const float* __restrict__ t_dmd,
                                          bf16* __restrict__ dv_pred, float t_k, int B,
                                          size_t elems_per_sample) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * elems_per_sample;
    if (idx >= total) return;
    int b = static_cast<int>(idx / elems_per_sample);
    float coeff = -(1.0f - t_dmd[b]) * t_k;
    float g = __bfloat162float(dv_pred[idx]) + __bfloat162float(dx_t_gan[idx]) * coeff;
    dv_pred[idx] = __float2bfloat16(g);
}

void logistic_gan_fwd_bwd_async(CudaContext& ctx, const bf16* logits, bf16* dlogit, int B,
                                float target_sign, float weight, float* d_loss_out) {
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_loss_out, 0, sizeof(float), ctx.stream));
    logistic_gan_loss_kernel<<<static_cast<int>(ceil_div(static_cast<size_t>(B), 256ULL)), 256, 0,
                               ctx.stream>>>(logits, dlogit, B, target_sign, weight, d_loss_out);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

/**
 * @brief O(1) allocation-free bijective permutation over [0, n) via cycle-walking 4-round Feistel.
 */
inline int permute_index(int pos, int n, uint64_t seed) {
    if (n <= 1) return 0;
    int bits = 0;
    while ((1ULL << bits) < static_cast<uint64_t>(n)) ++bits;
    if (bits < 2) bits = 2;
    if (bits & 1) ++bits;
    int half = bits / 2;
    uint64_t mask = (1ULL << half) - 1ULL;
    uint64_t x = static_cast<uint64_t>(pos);
    do {
        uint64_t L = x >> half;
        uint64_t R = x & mask;
        for (int r = 0; r < 4; ++r) {
            uint64_t h = (R ^ seed ^ (static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL));
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
            h = h ^ (h >> 31);
            uint64_t next_L = R;
            uint64_t next_R = (L ^ h) & mask;
            L = next_L;
            R = next_R;
        }
        x = (L << half) | R;
    } while (x >= static_cast<uint64_t>(n));
    return static_cast<int>(x);
}

}  // namespace

// ============================================================================
// Binary .uditshard dataset reader (zero-copy mmap + double-buffered async H2D)
// ============================================================================
ShardDatasetReader::ShardDatasetReader(const std::string& shard_path) : path_(shard_path) {
    constexpr size_t kHeaderBytes = sizeof(uint64_t) + sizeof(uint32_t) + 8 * sizeof(int32_t);

    fd_ = ::open(path_.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Cannot open dataset shard: " + path_);
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < kHeaderBytes) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("Invalid or truncated dataset shard: " + path_);
    }
    mmap_size_ = static_cast<size_t>(st.st_size);

    void* mapped = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    const uint8_t* base_ptr = nullptr;
    if (mapped != MAP_FAILED) {
        mmap_ptr_ = mapped;
#ifdef MADV_SEQUENTIAL
        ::madvise(mmap_ptr_, mmap_size_, MADV_SEQUENTIAL);
#endif
        base_ptr = static_cast<const uint8_t*>(mmap_ptr_);
    } else {
        // Fallback to host RAM buffer if mmap is unsupported
        ::close(fd_);
        fd_ = -1;
        std::ifstream f(path_, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open dataset shard: " + path_);
        raw_data_.resize(mmap_size_);
        f.read(reinterpret_cast<char*>(raw_data_.data()), static_cast<std::streamsize>(mmap_size_));
        if (!f || static_cast<size_t>(f.gcount()) != mmap_size_) {
            throw std::runtime_error("Failed reading dataset shard fallback buffer: " + path_);
        }
        base_ptr = raw_data_.data();
    }

    auto cleanup_mapping = [&]() {
        if (mmap_ptr_) {
            ::munmap(mmap_ptr_, mmap_size_);
            mmap_ptr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    };

    uint64_t magic = 0;
    uint32_t ver = 0;
    int32_t hdr[8]{};
    std::memcpy(&magic, base_ptr, sizeof(magic));
    std::memcpy(&ver, base_ptr + sizeof(magic), sizeof(ver));
    std::memcpy(hdr, base_ptr + sizeof(magic) + sizeof(ver), sizeof(hdr));

    if (magic != UDIT_SHARD_MAGIC || ver != UDIT_SHARD_VERSION) {
        cleanup_mapping();
        throw std::runtime_error("Invalid .uditshard magic or version: " + path_);
    }

    num_samples_ = hdr[0];
    latent_c_ = hdr[1];
    height_ = hdr[2];
    width_ = hdr[3];
    text_len_ = hdr[4];
    d_txt_ = hdr[5];
    d_dino_ = hdr[6];
    d_teacher_ = hdr[7];
    data_offset_ = kHeaderBytes;

    if (num_samples_ < 0 || latent_c_ <= 0 || height_ <= 0 || width_ <= 0 || (height_ % 16) != 0 ||
        (width_ % 16) != 0 || text_len_ <= 0 || d_txt_ <= 0 || d_dino_ < 0 || d_teacher_ < 0) {
        cleanup_mapping();
        throw std::runtime_error("Invalid .uditshard header dimensions: " + path_);
    }

    size_t lat_elems = static_cast<size_t>(latent_c_) * static_cast<size_t>(height_ / 8) *
                       static_cast<size_t>(width_ / 8);
    size_t txt_elems = static_cast<size_t>(text_len_) * static_cast<size_t>(d_txt_);
    size_t mask_bytes = static_cast<size_t>(text_len_);
    size_t dino_elems =
        (d_dino_ > 0) ? (static_cast<size_t>(height_ / 16) * static_cast<size_t>(width_ / 16) *
                         static_cast<size_t>(d_dino_))
                      : 0;
    size_t tv_elems = (d_teacher_ > 0) ? lat_elems : 0;
    size_t tf_elems =
        (d_teacher_ > 0) ? (static_cast<size_t>(height_ / 16) * static_cast<size_t>(width_ / 16) *
                            static_cast<size_t>(d_teacher_))
                         : 0;
    sample_bytes_ =
        (lat_elems + txt_elems + dino_elems + tv_elems + 2 * tf_elems) * sizeof(uint16_t) +
        mask_bytes;

    size_t payload_avail = mmap_size_ - data_offset_;
    if (sample_bytes_ == 0 || static_cast<size_t>(num_samples_) > (payload_avail / sample_bytes_)) {
        cleanup_mapping();
        throw std::runtime_error("Truncated .uditshard payload: " + path_);
    }

    payload_ptr_ = base_ptr + data_offset_;
}

ShardDatasetReader::~ShardDatasetReader() {
    if (compute_sync_event_) {
        cudaEventSynchronize(compute_sync_event_);
        cudaEventDestroy(compute_sync_event_);
        compute_sync_event_ = nullptr;
    }
    for (int s = 0; s < 2; ++s) {
        if (copy_done_[s]) {
            cudaEventSynchronize(copy_done_[s]);
            cudaEventDestroy(copy_done_[s]);
            copy_done_[s] = nullptr;
        }
    }
    if (mmap_ptr_) {
        ::munmap(mmap_ptr_, mmap_size_);
        mmap_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void ShardDatasetReader::prefetch_batch_async(CudaContext& ctx, int start_idx, int batch_size,
                                              TrainingBatch& out, int slot, int sample_limit,
                                              uint64_t shuffle_seed) {
    if (num_samples_ <= 0) throw std::runtime_error("Empty shard: " + path_);
    if (batch_size <= 0) {
        throw std::invalid_argument("batch_size must be positive in prefetch_batch_async");
    }
    int s = slot & 1;
    int effective_n =
        (sample_limit > 0 && sample_limit < num_samples_) ? sample_limit : num_samples_;

    if (copy_done_[s] == nullptr) {
        UDIT_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done_[s], cudaEventDisableTiming));
    } else {
        // Ensure prior DMA from this pinned host staging slot has completed before refilling
        UDIT_CUDA_CHECK(cudaEventSynchronize(copy_done_[s]));
    }

    out.B = batch_size;
    out.L = text_len_;
    out.H = height_;
    out.W = width_;

    const size_t lat_elems = static_cast<size_t>(latent_c_) * (height_ / 8) * (width_ / 8);
    const size_t txt_elems = static_cast<size_t>(text_len_) * d_txt_;
    const size_t dino_elems =
        (d_dino_ > 0) ? (static_cast<size_t>(height_ / 16) * (width_ / 16) * d_dino_) : 0;
    const size_t tv_elems = (d_teacher_ > 0) ? lat_elems : 0;
    const size_t tf_elems =
        (d_teacher_ > 0) ? (static_cast<size_t>(height_ / 16) * (width_ / 16) * d_teacher_) : 0;

    pin_lat_[s].resize(static_cast<size_t>(batch_size) * lat_elems);
    pin_txt_[s].resize(static_cast<size_t>(batch_size) * txt_elems);
    pin_mask_[s].resize(static_cast<size_t>(batch_size) * text_len_);
    if (dino_elems > 0) pin_dino_[s].resize(static_cast<size_t>(batch_size) * dino_elems);
    if (tv_elems > 0) {
        pin_tv_[s].resize(static_cast<size_t>(batch_size) * tv_elems);
        pin_tf0_[s].resize(static_cast<size_t>(batch_size) * tf_elems);
        pin_tf1_[s].resize(static_cast<size_t>(batch_size) * tf_elems);
    }

    const size_t lat_bytes = lat_elems * sizeof(bf16);
    const size_t txt_bytes = txt_elems * sizeof(bf16);
    const size_t mask_bytes = static_cast<size_t>(text_len_);
    const size_t dino_bytes = dino_elems * sizeof(bf16);
    const size_t tv_bytes = tv_elems * sizeof(bf16);
    const size_t tf_bytes = tf_elems * sizeof(bf16);

    for (int b = 0; b < batch_size; ++b) {
        int64_t gidx = static_cast<int64_t>(start_idx) + static_cast<int64_t>(b);
        int64_t rem = gidx % static_cast<int64_t>(effective_n);
        if (rem < 0) rem += effective_n;
        int pos = static_cast<int>(rem);
        int sidx = pos;
        if (shuffle_seed != 0) {
            int64_t epoch = (gidx - rem) / static_cast<int64_t>(effective_n);
            uint64_t epoch_seed =
                shuffle_seed ^ (static_cast<uint64_t>(epoch) * 0x9e3779b97f4a7c15ULL);
            sidx = permute_index(pos, effective_n, epoch_seed);
        }

        const uint8_t* ptr = payload_ptr_ + static_cast<size_t>(sidx) * sample_bytes_;
        std::memcpy(pin_lat_[s].data() + static_cast<size_t>(b) * lat_elems, ptr, lat_bytes);
        ptr += lat_bytes;
        std::memcpy(pin_txt_[s].data() + static_cast<size_t>(b) * txt_elems, ptr, txt_bytes);
        ptr += txt_bytes;
        std::memcpy(pin_mask_[s].data() + static_cast<size_t>(b) * text_len_, ptr, mask_bytes);
        ptr += mask_bytes;
        if (dino_elems > 0) {
            std::memcpy(pin_dino_[s].data() + static_cast<size_t>(b) * dino_elems, ptr, dino_bytes);
            ptr += dino_bytes;
        }
        if (tv_elems > 0) {
            std::memcpy(pin_tv_[s].data() + static_cast<size_t>(b) * tv_elems, ptr, tv_bytes);
            ptr += tv_bytes;
            std::memcpy(pin_tf0_[s].data() + static_cast<size_t>(b) * tf_elems, ptr, tf_bytes);
            ptr += tf_bytes;
            std::memcpy(pin_tf1_[s].data() + static_cast<size_t>(b) * tf_elems, ptr, tf_bytes);
            ptr += tf_bytes;
        }
    }

    out.x0_latent.copy_from_host(pin_lat_[s].data(), pin_lat_[s].size(), ctx.copy_stream);
    out.txt_hidden.copy_from_host(pin_txt_[s].data(), pin_txt_[s].size(), ctx.copy_stream);
    out.text_mask.copy_from_host(pin_mask_[s].data(), pin_mask_[s].size(), ctx.copy_stream);
    if (dino_elems > 0) {
        out.dino_features.copy_from_host(pin_dino_[s].data(), pin_dino_[s].size(), ctx.copy_stream);
    } else {
        out.dino_features.resize(0, ctx.copy_stream);
    }
    if (tv_elems > 0) {
        out.teacher_v.copy_from_host(pin_tv_[s].data(), pin_tv_[s].size(), ctx.copy_stream);
        out.teacher_feat0.copy_from_host(pin_tf0_[s].data(), pin_tf0_[s].size(), ctx.copy_stream);
        out.teacher_feat1.copy_from_host(pin_tf1_[s].data(), pin_tf1_[s].size(), ctx.copy_stream);
    } else {
        out.teacher_v.resize(0, ctx.copy_stream);
        out.teacher_feat0.resize(0, ctx.copy_stream);
        out.teacher_feat1.resize(0, ctx.copy_stream);
    }

    UDIT_CUDA_CHECK(cudaEventRecord(copy_done_[s], ctx.copy_stream));
}

void ShardDatasetReader::wait_prefetch_on_compute(CudaContext& ctx, int slot) {
    int s = slot & 1;
    if (copy_done_[s] != nullptr) {
        UDIT_CUDA_CHECK(cudaStreamWaitEvent(ctx.stream, copy_done_[s], 0));
    }
}

void ShardDatasetReader::read_batch(CudaContext& ctx, int start_idx, int batch_size,
                                    TrainingBatch& out, int sample_limit) {
    // Order copy_stream after any prior compute reading `out`, without aliasing prefetch slot 1
    if (compute_sync_event_ == nullptr) {
        UDIT_CUDA_CHECK(cudaEventCreateWithFlags(&compute_sync_event_, cudaEventDisableTiming));
    }
    UDIT_CUDA_CHECK(cudaEventRecord(compute_sync_event_, ctx.stream));
    UDIT_CUDA_CHECK(cudaStreamWaitEvent(ctx.copy_stream, compute_sync_event_, 0));
    prefetch_batch_async(ctx, start_idx, batch_size, out, 0, sample_limit, 0);
    wait_prefetch_on_compute(ctx, 0);
}

// ============================================================================
// UDiTTrainer
// ============================================================================
UDiTTrainer::UDiTTrainer(UDiTModel& model) : model_(model), ctx_(model.context()) {}

UDiTTrainer::~UDiTTrainer() { invalidate_sample_graph(); }

void UDiTTrainer::invalidate_sample_graph() {
    if (sample_graph_exec_ != nullptr) {
        cudaGraphExecDestroy(sample_graph_exec_);
        sample_graph_exec_ = nullptr;
    }
    sample_graph_valid_ = false;
}

void UDiTTrainer::fill_gaussian_bf16(DeviceBuffer<bf16>& buf, size_t count) {
    size_t gen_n = (count % 2 == 0) ? count : (count + 1);
    f32_rng_tmp_.resize(gen_n, ctx_.stream);
    buf.resize(count, ctx_.stream);
    UDIT_CURAND_CHECK(curandGenerateNormal(ctx_.curand_gen, f32_rng_tmp_.data(), gen_n, 0.0f, 1.0f));
    f32_to_bf16_kernel<<<static_cast<int>(ceil_div(count, 256ULL)), 256, 0, ctx_.stream>>>(
        f32_rng_tmp_.data(), buf.data(), count);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

TrainStepMetrics UDiTTrainer::step_stage1_2(const TrainingBatch& batch, int step_idx,
                                            const float* fixed_t_opt, const bf16* fixed_eps_opt,
                                            bool zero_grad_before, bool apply_optimizer,
                                            float inv_accum_scale, bool sync_metrics) {
    invalidate_sample_graph();
    const auto& cfg = model_.config();
    if (cfg.stage == TrainStage::STAGE1_WARMUP_256 && step_idx > cfg.stage1_max_warmup_steps) {
        throw std::runtime_error(
            "Stage 1 (256px) warmup step cap exceeded (RFC Invariant #1: do not overtrain 256px)");
    }
    if (batch.B <= 0 || batch.L <= 0 || batch.L > cfg.max_text_len || batch.H <= 0 ||
        batch.W <= 0 || (batch.H % 32) != 0 || (batch.W % 32) != 0) {
        throw std::invalid_argument("Invalid batch dimensions in step_stage1_2");
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    size_t elems_per_sample = static_cast<size_t>(cfg.latent_channels) * (batch.H / 8) * (batch.W / 8);
    size_t total_elems = static_cast<size_t>(batch.B) * elems_per_sample;
    size_t expected_txt = static_cast<size_t>(batch.B) * batch.L * cfg.d_txt;
    if (batch.x0_latent.size() != total_elems || batch.txt_hidden.size() != expected_txt ||
        (!batch.text_mask.empty() &&
         batch.text_mask.size() != static_cast<size_t>(batch.B) * batch.L)) {
        throw std::invalid_argument("TrainingBatch tensor sizes do not match model config");
    }

    t_buf_.resize(batch.B, ctx_.stream);
    if (fixed_t_opt != nullptr) {
        UDIT_CUDA_CHECK(cudaMemcpyAsync(t_buf_.data(), fixed_t_opt, batch.B * sizeof(float),
                                        cudaMemcpyDeviceToDevice, ctx_.stream));
    } else {
        sample_shifted_logit_normal_t(ctx_, t_buf_.data(), batch.B, cfg.shift_alpha);
    }

    if (fixed_eps_opt != nullptr) {
        eps_buf_.copy_from_device(fixed_eps_opt, total_elems, ctx_.stream);
    } else {
        fill_gaussian_bf16(eps_buf_, total_elems);
    }

    x_t_buf_.resize(total_elems, ctx_.stream);
    v_target_buf_.resize(total_elems, ctx_.stream);
    dv_pred_buf_.resize(total_elems, ctx_.stream);
    rect_flow_interpolate(ctx_, batch.x0_latent.data(), eps_buf_.data(), t_buf_.data(),
                          x_t_buf_.data(), v_target_buf_.data(), batch.B, elems_per_sample);

    // Online CFG text dropout (disabled when fixed_t_opt is supplied for deterministic tests)
    const uint8_t* mask_ptr = batch.text_mask.empty() ? nullptr : batch.text_mask.data();
    if (cfg.cfg_dropout > 0.0f && fixed_t_opt == nullptr) {
        size_t mask_n = static_cast<size_t>(batch.B) * batch.L;
        dropped_mask_buf_.resize(mask_n, ctx_.stream);
        uint64_t drop_id = ++cfg_dropout_counter_;
        uint64_t drop_seed = cfg.seed ^ (drop_id * 0x9e3779b97f4a7c15ULL) ^
                             (static_cast<uint64_t>(step_idx) * 0xBF58476D1CE4E5B9ULL) ^
                             0xA5A5A5A5ULL;
        apply_cfg_dropout_mask_kernel<<<static_cast<int>(ceil_div(mask_n, 256ULL)), 256, 0,
                                        ctx_.stream>>>(mask_ptr, dropped_mask_buf_.data(), batch.B,
                                                       batch.L, cfg.cfg_dropout, drop_seed);
        UDIT_CUDA_CHECK(cudaGetLastError());
        mask_ptr = dropped_mask_buf_.data();
    }

    bool use_repa = (!batch.dino_features.empty() && cfg.lambda_repa > 0.0f);
    if (use_repa) {
        if (!model_.has_aux_heads()) {
            throw std::runtime_error(
                "REPA loss requires model created with allocate_aux_heads=true");
        }
        size_t expected_dino =
            static_cast<size_t>(batch.B) * (batch.H / 16) * (batch.W / 16) * cfg.d_dino;
        if (batch.dino_features.size() != expected_dino) {
            throw std::invalid_argument("batch.dino_features size does not match cfg.d_dino");
        }
    }
    if (zero_grad_before) {
        model_.zero_grad();
    }
    model_.forward(x_t_buf_.data(), t_buf_.data(), batch.txt_hidden.data(), mask_ptr, batch.B,
                   batch.L, batch.H, batch.W, fwd_out_, true, use_repa, false, false);

    // Async loss computation on GPU (zero mid-step host sync between forward and backward)
    mse_loss_fwd_bwd_async(ctx_, fwd_out_.v_pred.data(), v_target_buf_.data(), dv_pred_buf_.data(),
                           total_elems, cfg.lambda_rf, false, ctx_.loss_slot_ptr(0));

    const bf16* drepa_ptr = nullptr;
    if (use_repa) {
        int num_tok = batch.B * (batch.H / 16) * (batch.W / 16);
        drepa_buf_.resize(static_cast<size_t>(num_tok) * cfg.d_dino, ctx_.stream);
        cosine_repa_loss_fwd_bwd_async(ctx_, fwd_out_.repa_proj.data(), batch.dino_features.data(),
                                       drepa_buf_.data(), num_tok, cfg.d_dino, cfg.lambda_repa,
                                       ctx_.loss_slot_ptr(1));
        drepa_ptr = drepa_buf_.data();
    }

    if (sync_metrics) {
        UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx_.h_pinned_scalars[0], ctx_.loss_slot_ptr(0),
                                        2 * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
    }

    model_.backward(dv_pred_buf_.data(), drepa_ptr, nullptr, nullptr, nullptr, nullptr);

    TrainStepMetrics m{};
    if (apply_optimizer) {
        m.grad_norm = model_.optimizer_step(step_idx, inv_accum_scale, sync_metrics);
    } else if (sync_metrics) {
        ctx_.sync();
    }

    if (sync_metrics) {
        m.rf_loss = ctx_.h_pinned_scalars[0];
        m.repa_loss = use_repa ? ctx_.h_pinned_scalars[1] : 0.0f;
        m.total_loss = cfg.lambda_rf * m.rf_loss + cfg.lambda_repa * m.repa_loss;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    m.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return m;
}

TrainStepMetrics UDiTTrainer::step_stage3_distill(const TrainingBatch& batch, int step_idx,
                                                  float repa_weight_override,
                                                  bool zero_grad_before, bool apply_optimizer,
                                                  float inv_accum_scale, bool sync_metrics) {
    invalidate_sample_graph();
    const auto& cfg = model_.config();
    if (!cfg.teacher_license_confirmed) {
        throw std::runtime_error(
            "Stage 3 distillation blocked (RFC Invariant #5: set teacher_license_confirmed=true "
            "after confirming FLUX.2-klein-4B Apache-2.0 license compliance)");
    }
    if (batch.B <= 0 || batch.L <= 0 || batch.L > cfg.max_text_len || batch.H <= 0 ||
        batch.W <= 0 || (batch.H % 32) != 0 || (batch.W % 32) != 0) {
        throw std::invalid_argument("Invalid batch dimensions in step_stage3_distill");
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    size_t elems_per_sample = static_cast<size_t>(cfg.latent_channels) * (batch.H / 8) * (batch.W / 8);
    size_t total_elems = static_cast<size_t>(batch.B) * elems_per_sample;
    size_t expected_txt = static_cast<size_t>(batch.B) * batch.L * cfg.d_txt;
    if (batch.x0_latent.size() != total_elems || batch.txt_hidden.size() != expected_txt ||
        (!batch.text_mask.empty() &&
         batch.text_mask.size() != static_cast<size_t>(batch.B) * batch.L)) {
        throw std::invalid_argument("TrainingBatch tensor sizes do not match model config");
    }

    t_buf_.resize(batch.B, ctx_.stream);
    sample_shifted_logit_normal_t(ctx_, t_buf_.data(), batch.B, cfg.shift_alpha);
    fill_gaussian_bf16(eps_buf_, total_elems);

    x_t_buf_.resize(total_elems, ctx_.stream);
    v_target_buf_.resize(total_elems, ctx_.stream);
    dv_pred_buf_.resize(total_elems, ctx_.stream);
    rect_flow_interpolate(ctx_, batch.x0_latent.data(), eps_buf_.data(), t_buf_.data(),
                          x_t_buf_.data(), v_target_buf_.data(), batch.B, elems_per_sample);

    const uint8_t* mask_ptr = batch.text_mask.empty() ? nullptr : batch.text_mask.data();
    if (cfg.cfg_dropout > 0.0f) {
        size_t mask_n = static_cast<size_t>(batch.B) * batch.L;
        dropped_mask_buf_.resize(mask_n, ctx_.stream);
        uint64_t drop_id = ++cfg_dropout_counter_;
        uint64_t drop_seed = cfg.seed ^ (drop_id * 0x9e3779b97f4a7c15ULL) ^
                             (static_cast<uint64_t>(step_idx) * 0xBF58476D1CE4E5B9ULL) ^
                             0x5A5A5A5AULL;
        apply_cfg_dropout_mask_kernel<<<static_cast<int>(ceil_div(mask_n, 256ULL)), 256, 0,
                                        ctx_.stream>>>(mask_ptr, dropped_mask_buf_.data(), batch.B,
                                                       batch.L, cfg.cfg_dropout, drop_seed);
        UDIT_CUDA_CHECK(cudaGetLastError());
        mask_ptr = dropped_mask_buf_.data();
    }

    float w_repa = (repa_weight_override >= 0.0f) ? repa_weight_override : cfg.lambda_repa;
    bool use_repa = (!batch.dino_features.empty() && w_repa > 0.0f);
    bool use_feat = (!batch.teacher_feat0.empty() && !batch.teacher_feat1.empty() &&
                     cfg.lambda_feat_64 > 0.0f);
    bool use_tv = (!batch.teacher_v.empty() && cfg.lambda_teacher_v > 0.0f);
    if ((use_repa || use_feat) && !model_.has_aux_heads()) {
        throw std::runtime_error(
            "Stage 3 REPA/feature distillation requires model created with allocate_aux_heads=true");
    }
    if (use_repa) {
        size_t expected_dino =
            static_cast<size_t>(batch.B) * (batch.H / 16) * (batch.W / 16) * cfg.d_dino;
        if (batch.dino_features.size() != expected_dino) {
            throw std::invalid_argument("batch.dino_features size does not match cfg.d_dino");
        }
    }
    if (use_tv && batch.teacher_v.size() != total_elems) {
        throw std::invalid_argument("batch.teacher_v size does not match latent shape");
    }
    if (use_feat) {
        size_t expected_tf =
            static_cast<size_t>(batch.B) * (batch.H / 16) * (batch.W / 16) * cfg.d_teacher;
        if (batch.teacher_feat0.size() != expected_tf ||
            batch.teacher_feat1.size() != expected_tf) {
            throw std::invalid_argument("batch.teacher_feat0/1 size does not match cfg.d_teacher");
        }
    }

    if (zero_grad_before) {
        model_.zero_grad();
    }
    model_.forward(x_t_buf_.data(), t_buf_.data(), batch.txt_hidden.data(), mask_ptr, batch.B,
                   batch.L, batch.H, batch.W, fwd_out_, true, use_repa, use_feat, false);

    mse_loss_fwd_bwd_async(ctx_, fwd_out_.v_pred.data(), v_target_buf_.data(), dv_pred_buf_.data(),
                           total_elems, cfg.lambda_rf, false, ctx_.loss_slot_ptr(0));
    if (use_tv) {
        mse_loss_fwd_bwd_async(ctx_, fwd_out_.v_pred.data(), batch.teacher_v.data(),
                               dv_pred_buf_.data(), total_elems, cfg.lambda_teacher_v, true,
                               ctx_.loss_slot_ptr(1));
    }

    const bf16* drepa_ptr = nullptr;
    if (use_repa) {
        int num_tok = batch.B * (batch.H / 16) * (batch.W / 16);
        drepa_buf_.resize(static_cast<size_t>(num_tok) * cfg.d_dino, ctx_.stream);
        cosine_repa_loss_fwd_bwd_async(ctx_, fwd_out_.repa_proj.data(), batch.dino_features.data(),
                                       drepa_buf_.data(), num_tok, cfg.d_dino, w_repa,
                                       ctx_.loss_slot_ptr(2));
        drepa_ptr = drepa_buf_.data();
    }

    const bf16* df0_ptr = nullptr;
    const bf16* df1_ptr = nullptr;
    if (use_feat) {
        int num_tok = batch.B * (batch.H / 16) * (batch.W / 16);
        dfeat0_buf_.resize(static_cast<size_t>(num_tok) * cfg.d_teacher, ctx_.stream);
        dfeat1_buf_.resize(static_cast<size_t>(num_tok) * cfg.d_teacher, ctx_.stream);
        feature_distill_loss_fwd_bwd_async(ctx_, fwd_out_.feat_proj0.data(),
                                           batch.teacher_feat0.data(), dfeat0_buf_.data(), num_tok,
                                           cfg.d_teacher, 0.5f * cfg.lambda_feat_64,
                                           ctx_.loss_slot_ptr(3));
        feature_distill_loss_fwd_bwd_async(ctx_, fwd_out_.feat_proj1.data(),
                                           batch.teacher_feat1.data(), dfeat1_buf_.data(), num_tok,
                                           cfg.d_teacher, 0.5f * cfg.lambda_feat_64,
                                           ctx_.loss_slot_ptr(4));
        df0_ptr = dfeat0_buf_.data();
        df1_ptr = dfeat1_buf_.data();
    }

    if (sync_metrics) {
        UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx_.h_pinned_scalars[0], ctx_.loss_slot_ptr(0),
                                        5 * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
    }

    model_.backward(dv_pred_buf_.data(), drepa_ptr, df0_ptr, df1_ptr, nullptr, nullptr);

    TrainStepMetrics m{};
    if (apply_optimizer) {
        m.grad_norm = model_.optimizer_step(step_idx, inv_accum_scale, sync_metrics);
    } else if (sync_metrics) {
        ctx_.sync();
    }

    if (sync_metrics) {
        m.rf_loss = ctx_.h_pinned_scalars[0];
        m.teacher_v_loss = use_tv ? ctx_.h_pinned_scalars[1] : 0.0f;
        m.repa_loss = use_repa ? ctx_.h_pinned_scalars[2] : 0.0f;
        m.feat_64_loss = use_feat ? 0.5f * (ctx_.h_pinned_scalars[3] + ctx_.h_pinned_scalars[4])
                                  : 0.0f;
        m.total_loss = cfg.lambda_rf * m.rf_loss + cfg.lambda_teacher_v * m.teacher_v_loss +
                       cfg.lambda_feat_64 * m.feat_64_loss + w_repa * m.repa_loss;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    m.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return m;
}

TrainStepMetrics UDiTTrainer::step_stage4_dmd2(const TrainingBatch& batch, UDiTModel& real_teacher,
                                               UDiTModel& fake_critic, int step_idx) {
    invalidate_sample_graph();
    const auto& cfg = model_.config();
    if (batch.B <= 0 || batch.L <= 0 || batch.L > cfg.max_text_len || batch.H <= 0 ||
        batch.W <= 0 || (batch.H % 32) != 0 || (batch.W % 32) != 0) {
        throw std::invalid_argument("Invalid batch dimensions in step_stage4_dmd2");
    }
    auto t0 = std::chrono::high_resolution_clock::now();

    const size_t elems_per_sample =
        static_cast<size_t>(cfg.latent_channels) * (batch.H / 8) * (batch.W / 8);
    const size_t total_elems = static_cast<size_t>(batch.B) * elems_per_sample;
    if (batch.x0_latent.size() != total_elems ||
        batch.txt_hidden.size() != static_cast<size_t>(batch.B) * batch.L * cfg.d_txt ||
        (!batch.text_mask.empty() &&
         batch.text_mask.size() != static_cast<size_t>(batch.B) * batch.L)) {
        throw std::invalid_argument("TrainingBatch tensor sizes do not match model config");
    }
    const int nfe = std::max(1, cfg.dmd2_nfe_steps);
    const int ttur = std::max(1, cfg.dmd2_ttur_critic_steps);
    const bool update_student = ((step_idx % ttur) == 0);
    const bool use_gan = (cfg.lambda_gan > 0.0f);
    const uint8_t* mask_ptr = batch.text_mask.empty() ? nullptr : batch.text_mask.data();

    // Build shifted NFE schedule from t=1 -> t=0
    std::vector<float> t_sched(nfe + 1);
    for (int k = 0; k <= nfe; ++k) {
        float u = 1.0f - static_cast<float>(k) / static_cast<float>(nfe);
        t_sched[k] = (cfg.shift_alpha * u) / (1.0f + (cfg.shift_alpha - 1.0f) * u);
    }

    // 1. On-policy backward simulation: cover all nfe steps even when gcd(nfe, ttur) > 1
    int k_grad = update_student ? ((step_idx / ttur) % nfe) : (step_idx % nfe);
    dmd_z_roll_.resize(total_elems, ctx_.stream);
    fill_gaussian_bf16(dmd_z_roll_, total_elems);

    dmd_t_step_dev_.resize(batch.B, ctx_.stream);
    int b_blocks = static_cast<int>(ceil_div(static_cast<size_t>(batch.B), 256ULL));
    for (int k = 0; k < k_grad; ++k) {
        fill_f32_kernel<<<b_blocks, 256, 0, ctx_.stream>>>(dmd_t_step_dev_.data(), t_sched[k],
                                                           batch.B);
        UDIT_CUDA_CHECK(cudaGetLastError());
        model_.forward(dmd_z_roll_.data(), dmd_t_step_dev_.data(), batch.txt_hidden.data(),
                       mask_ptr, batch.B, batch.L, batch.H, batch.W, step_out_, false, false, false,
                       false, false, /*reuse_text_cache=*/(k > 0));
        euler_rf_step(ctx_, dmd_z_roll_.data(), step_out_.v_pred.data(),
                      t_sched[k] - t_sched[k + 1], total_elems);
    }

    // Final prediction of clean x0_hat at t_k (only save activations on student-update steps)
    float t_k = t_sched[k_grad];
    fill_f32_kernel<<<b_blocks, 256, 0, ctx_.stream>>>(dmd_t_step_dev_.data(), t_k, batch.B);
    UDIT_CUDA_CHECK(cudaGetLastError());
    if (update_student) {
        model_.zero_grad();
    }
    model_.forward(dmd_z_roll_.data(), dmd_t_step_dev_.data(), batch.txt_hidden.data(), mask_ptr,
                   batch.B, batch.L, batch.H, batch.W, fwd_out_, /*save_for_backward=*/update_student,
                   false, false, false, false,
                   /*reuse_text_cache=*/(!update_student && k_grad > 0));

    // x0_hat = z_roll - t_k * v_student
    dmd_x0_hat_.copy_from_device(dmd_z_roll_.data(), total_elems, ctx_.stream);
    euler_rf_step(ctx_, dmd_x0_hat_.data(), fwd_out_.v_pred.data(), t_k, total_elems);

    // 2. Re-noise x0_hat at t_dmd
    t_buf_.resize(batch.B, ctx_.stream);
    sample_shifted_logit_normal_t(ctx_, t_buf_.data(), batch.B, cfg.shift_alpha);
    fill_gaussian_bf16(eps_buf_, total_elems);
    x_t_buf_.resize(total_elems, ctx_.stream);
    v_target_buf_.resize(total_elems, ctx_.stream);
    rect_flow_interpolate(ctx_, dmd_x0_hat_.data(), eps_buf_.data(), t_buf_.data(), x_t_buf_.data(),
                          v_target_buf_.data(), batch.B, elems_per_sample);

    // Single fused fake_critic forward on (x_t_buf_, t_buf_) reused by DMD2, GAN gen, and critic RF
    fake_critic.forward(x_t_buf_.data(), t_buf_.data(), batch.txt_hidden.data(), mask_ptr, batch.B,
                        batch.L, batch.H, batch.W, fake_out_, /*save_for_backward=*/true, false,
                        false, /*run_disc=*/use_gan);
    if (use_gan && fake_out_.disc_logit.empty()) {
        throw std::runtime_error(
            "Stage 4 DMD2 with lambda_gan > 0 requires fake_critic with allocate_aux_heads=true");
    }

    TrainStepMetrics m{};

    // 3. Student generator branch (gated behind TTUR update_student)
    if (update_student) {
        const size_t txt_elems = static_cast<size_t>(batch.B) * batch.L * cfg.d_txt;
        const size_t mask_elems = static_cast<size_t>(batch.B) * batch.L;
        static std::atomic<uint32_t> teacher_txt_toggle{0};
        size_t txt_off =
            (teacher_txt_toggle.fetch_add(1, std::memory_order_relaxed) & 1U) ? 128ULL : 0ULL;

        const bf16* v_real_ptr = nullptr;
        if (cfg.teacher_cfg_scale > 1.0001f) {
            // Batched 2*B CFG evaluation for frozen real_teacher: [uncond (mask=0), cond]
            cfg_x_buf_.resize(2 * total_elems, ctx_.stream);
            cfg_t_buf_.resize(2 * static_cast<size_t>(batch.B), ctx_.stream);
            cfg_txt_buf_.resize(2 * txt_elems + 128ULL, ctx_.stream);
            cfg_mask_buf_.resize(2 * mask_elems, ctx_.stream);
            cfg_v_comb_.resize(total_elems, ctx_.stream);

            bf16* cfg_txt_ptr = cfg_txt_buf_.data() + txt_off;
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_x_buf_.data(), x_t_buf_.data(),
                                            total_elems * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_x_buf_.data() + total_elems, x_t_buf_.data(),
                                            total_elems * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_t_buf_.data(), t_buf_.data(),
                                            batch.B * sizeof(float), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_t_buf_.data() + batch.B, t_buf_.data(),
                                            batch.B * sizeof(float), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_txt_ptr, batch.txt_hidden.data(),
                                            txt_elems * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_txt_ptr + txt_elems, batch.txt_hidden.data(),
                                            txt_elems * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            // Empty-prompt unconditional mask (all 0s) for slot 0; real mask for slot 1
            UDIT_CUDA_CHECK(cudaMemsetAsync(cfg_mask_buf_.data(), 0, mask_elems, ctx_.stream));
            if (mask_ptr != nullptr) {
                UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_mask_buf_.data() + mask_elems, mask_ptr,
                                                mask_elems, cudaMemcpyDeviceToDevice, ctx_.stream));
            } else {
                UDIT_CUDA_CHECK(
                    cudaMemsetAsync(cfg_mask_buf_.data() + mask_elems, 1, mask_elems, ctx_.stream));
            }

            real_teacher.forward(cfg_x_buf_.data(), cfg_t_buf_.data(), cfg_txt_ptr,
                                 cfg_mask_buf_.data(), 2 * batch.B, batch.L, batch.H, batch.W,
                                 real_out_, false, false, false, false);
            cfg_combine_velocity(ctx_, real_out_.v_pred.data(),
                                 real_out_.v_pred.data() + total_elems, cfg_v_comb_.data(),
                                 cfg.teacher_cfg_scale, total_elems);
            v_real_ptr = cfg_v_comb_.data();
        } else {
            // Alternating 256B-aligned staging avoids stale inference text-cache across steps
            cfg_txt_buf_.resize(txt_elems + 128ULL, ctx_.stream);
            bf16* cfg_txt_ptr = cfg_txt_buf_.data() + txt_off;
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_txt_ptr, batch.txt_hidden.data(),
                                            txt_elems * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            real_teacher.forward(x_t_buf_.data(), t_buf_.data(), cfg_txt_ptr, mask_ptr, batch.B,
                                 batch.L, batch.H, batch.W, real_out_, false, false, false, false);
            v_real_ptr = real_out_.v_pred.data();
        }

        // DMD2 velocity surrogate: dx0_hat = t_dmd * (v_real_cfg - v_fake), dv_student = -t_k * dx0_hat
        dmd_dx0_hat_.resize(total_elems, ctx_.stream);
        dmd2_velocity_surrogate_bwd_async(ctx_, v_real_ptr, fake_out_.v_pred.data(), t_buf_.data(),
                                          dmd_dx0_hat_.data(), batch.B, elems_per_sample, 1.0f,
                                          ctx_.loss_slot_ptr(0));

        dv_pred_buf_.resize(total_elems, ctx_.stream);
        scale_bf16_kernel<<<static_cast<int>(ceil_div(total_elems, 256ULL)), 256, 0, ctx_.stream>>>(
            dmd_dx0_hat_.data(), dv_pred_buf_.data(), -t_k, total_elems);
        UDIT_CUDA_CHECK(cudaGetLastError());

        // Optional GAN generator branch (reuses fake_critic saved activations + skips decoder bwd)
        if (use_gan) {
            dmd_dlogit_.resize(batch.B, ctx_.stream);
            dmd_dx_t_gan_.resize(total_elems, ctx_.stream);
            logistic_gan_fwd_bwd_async(ctx_, fake_out_.disc_logit.data(), dmd_dlogit_.data(),
                                       batch.B, +1.0f, cfg.lambda_gan, ctx_.loss_slot_ptr(1));
            fake_critic.zero_grad();
            fake_critic.backward(nullptr, nullptr, nullptr, nullptr, dmd_dlogit_.data(),
                                 dmd_dx_t_gan_.data(), /*skip_after_dit=*/true);
            // Exact chain rule per sample: d(x_t)/d(v_student) = -(1 - t_dmd[b]) * t_k
            scale_add_gan_grad_kernel<<<static_cast<int>(ceil_div(total_elems, 256ULL)), 256, 0,
                                        ctx_.stream>>>(dmd_dx_t_gan_.data(), t_buf_.data(),
                                                       dv_pred_buf_.data(), t_k, batch.B,
                                                       elems_per_sample);
            UDIT_CUDA_CHECK(cudaGetLastError());
        }

        model_.backward(dv_pred_buf_.data());
        m.grad_norm = model_.optimizer_step(step_idx, 1.0f, /*sync_metrics=*/true);
    }

    // 4. Train fake velocity critic (RF velocity matching on stop-grad x0_hat + GAN discriminator)
    fake_critic.zero_grad();
    dmd_dfake_v_.resize(total_elems, ctx_.stream);
    mse_loss_fwd_bwd_async(ctx_, fake_out_.v_pred.data(), v_target_buf_.data(), dmd_dfake_v_.data(),
                           total_elems, 1.0f, false, ctx_.loss_slot_ptr(2));

    const bf16* dlogit_ptr = nullptr;
    if (use_gan) {
        dmd_dlogit_fake_.resize(batch.B, ctx_.stream);
        logistic_gan_fwd_bwd_async(ctx_, fake_out_.disc_logit.data(), dmd_dlogit_fake_.data(),
                                   batch.B, -1.0f, cfg.lambda_gan, ctx_.loss_slot_ptr(3));
        dlogit_ptr = dmd_dlogit_fake_.data();
    }
    // Reuses fake_critic's read-only saved activations from the fused forward above
    fake_critic.backward(dmd_dfake_v_.data(), nullptr, nullptr, nullptr, dlogit_ptr, nullptr,
                         /*skip_after_dit=*/false);

    if (use_gan) {
        // Real-sample discriminator pass: stops & starts at Core DiT bottleneck (skips decoder!)
        dmd_x_t_real_.resize(total_elems, ctx_.stream);
        dmd_v_dummy_.resize(total_elems, ctx_.stream);
        rect_flow_interpolate(ctx_, batch.x0_latent.data(), eps_buf_.data(), t_buf_.data(),
                              dmd_x_t_real_.data(), dmd_v_dummy_.data(), batch.B, elems_per_sample);
        fake_critic.forward(dmd_x_t_real_.data(), t_buf_.data(), batch.txt_hidden.data(), mask_ptr,
                            batch.B, batch.L, batch.H, batch.W, real_disc_out_,
                            /*save_for_backward=*/true, false, false, /*run_disc=*/true,
                            /*stop_after_dit=*/true);
        dmd_dlogit_real_.resize(batch.B, ctx_.stream);
        logistic_gan_fwd_bwd_async(ctx_, real_disc_out_.disc_logit.data(), dmd_dlogit_real_.data(),
                                   batch.B, +1.0f, cfg.lambda_gan, ctx_.loss_slot_ptr(4));
        fake_critic.backward(nullptr, nullptr, nullptr, nullptr, dmd_dlogit_real_.data(), nullptr,
                             /*skip_after_dit=*/true);
    }

    fake_critic.optimizer_step(step_idx, 1.0f, /*sync_metrics=*/false);

    UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx_.h_pinned_scalars[0], ctx_.loss_slot_ptr(0),
                                    5 * sizeof(float), cudaMemcpyDeviceToHost, ctx_.stream));
    ctx_.sync();

    if (update_student) {
        m.dmd_loss = ctx_.h_pinned_scalars[0] + (use_gan ? cfg.lambda_gan * ctx_.h_pinned_scalars[1]
                                                         : 0.0f);
    }
    m.critic_loss = ctx_.h_pinned_scalars[2] +
                    (use_gan ? cfg.lambda_gan * (ctx_.h_pinned_scalars[3] + ctx_.h_pinned_scalars[4])
                             : 0.0f);
    m.total_loss = m.dmd_loss + m.critic_loss;

    auto t1 = std::chrono::high_resolution_clock::now();
    m.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return m;
}

void UDiTTrainer::sample_euler_rf(const bf16* txt_hidden, const uint8_t* text_mask,
                                  const bf16* txt_uncond_opt, const uint8_t* mask_uncond_opt, int B,
                                  int L, int H, int W, int nfe_steps, float shift_alpha,
                                  float cfg_scale, DeviceBuffer<bf16>& latent_out,
                                  const bf16* init_noise_opt) {
    const auto& cfg = model_.config();
    if (B <= 0) {
        throw std::invalid_argument("sample_euler_rf requires B > 0");
    }
    if (L <= 0 || L > cfg.max_text_len) {
        throw std::invalid_argument("sample_euler_rf requires L in [1, max_text_len]");
    }
    if (H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0) {
        throw std::invalid_argument("sample_euler_rf requires positive H and W multiples of 32px");
    }
    if (nfe_steps < 0) {
        throw std::invalid_argument("sample_euler_rf requires nfe_steps >= 0");
    }
    if (nfe_steps > 0 && !(shift_alpha > 0.0f && std::isfinite(shift_alpha))) {
        throw std::invalid_argument("sample_euler_rf requires finite shift_alpha > 0");
    }
    const size_t total = static_cast<size_t>(B) * cfg.latent_channels * (H / 8) * (W / 8);
    if (init_noise_opt != nullptr) {
        latent_out.copy_from_device(init_noise_opt, total, ctx_.stream);
    } else {
        fill_gaussian_bf16(latent_out, total);
    }
    if (nfe_steps <= 0) {
        ctx_.sync();
        return;
    }

    std::vector<float> t_sched(static_cast<size_t>(nfe_steps));
    std::vector<float> dt_sched(static_cast<size_t>(nfe_steps));
    auto eval_t = [&](int k) -> float {
        float u = 1.0f - static_cast<float>(k) / static_cast<float>(nfe_steps);
        return (shift_alpha * u) / (1.0f + (shift_alpha - 1.0f) * u);
    };
    for (int k = 0; k < nfe_steps; ++k) {
        float tk = eval_t(k);
        float tnext = eval_t(k + 1);
        t_sched[k] = tk;
        dt_sched[k] = tk - tnext;
    }

    const size_t sched_cap = std::max<size_t>(256ULL, static_cast<size_t>(nfe_steps));
    if (d_t_sched_.capacity() < sched_cap) {
        d_t_sched_.resize(sched_cap, ctx_.stream);
        d_dt_sched_.resize(sched_cap, ctx_.stream);
    }
    UDIT_CUDA_CHECK(cudaMemcpyAsync(d_t_sched_.data(), t_sched.data(),
                                    static_cast<size_t>(nfe_steps) * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx_.stream));
    UDIT_CUDA_CHECK(cudaMemcpyAsync(d_dt_sched_.data(), dt_sched.data(),
                                    static_cast<size_t>(nfe_steps) * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx_.stream));
    d_graph_step_.resize(1, ctx_.stream);
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_graph_step_.data(), 0, sizeof(int), ctx_.stream));

    const bool use_cfg = (cfg_scale > 1.0001f && txt_uncond_opt != nullptr);
    const uint8_t* eff_mask_ptr = nullptr;
    bool has_mask = false;

    if (use_cfg) {
        const size_t txt_n = static_cast<size_t>(B) * L * cfg.d_txt;
        const size_t mask_n = static_cast<size_t>(B) * L;

        cfg_txt_buf_.resize(2 * txt_n, ctx_.stream);
        UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_txt_buf_.data(), txt_uncond_opt, txt_n * sizeof(bf16),
                                        cudaMemcpyDeviceToDevice, ctx_.stream));
        UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_txt_buf_.data() + txt_n, txt_hidden,
                                        txt_n * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                        ctx_.stream));

        if (text_mask != nullptr || mask_uncond_opt != nullptr) {
            cfg_mask_buf_.resize(2 * mask_n, ctx_.stream);
            if (mask_uncond_opt != nullptr) {
                UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_mask_buf_.data(), mask_uncond_opt, mask_n,
                                                cudaMemcpyDeviceToDevice, ctx_.stream));
            } else {
                UDIT_CUDA_CHECK(cudaMemsetAsync(cfg_mask_buf_.data(), 1, mask_n, ctx_.stream));
            }
            if (text_mask != nullptr) {
                UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_mask_buf_.data() + mask_n, text_mask, mask_n,
                                                cudaMemcpyDeviceToDevice, ctx_.stream));
            } else {
                UDIT_CUDA_CHECK(
                    cudaMemsetAsync(cfg_mask_buf_.data() + mask_n, 1, mask_n, ctx_.stream));
            }
            eff_mask_ptr = cfg_mask_buf_.data();
            has_mask = true;
        }

        // Unconditionally encode the new prompt + 1D/3D-mRoPE once before the NFE loop
        model_.prepare_text_cache(cfg_txt_buf_.data(), eff_mask_ptr, 2 * B, L, H, W, step_out_);

        cfg_x_buf_.resize(2 * total, ctx_.stream);
        cfg_t_buf_.resize(2 * static_cast<size_t>(B), ctx_.stream);
        cfg_v_comb_.resize(total, ctx_.stream);
    } else {
        if (text_mask != nullptr) {
            const size_t mask_n = static_cast<size_t>(B) * L;
            sample_mask_buf_.copy_from_device(text_mask, mask_n, ctx_.stream);
            eff_mask_ptr = sample_mask_buf_.data();
            has_mask = true;
        }
        model_.prepare_text_cache(txt_hidden, eff_mask_ptr, B, L, H, W, step_out_);
        t_buf_.resize(B, ctx_.stream);
    }

    auto run_one_step = [&]() {
        if (use_cfg) {
            int t_blocks = static_cast<int>(ceil_div(static_cast<size_t>(2 * B), 256ULL));
            fill_f32_from_sched_kernel<<<t_blocks, 256, 0, ctx_.stream>>>(
                cfg_t_buf_.data(), d_t_sched_.data(), d_graph_step_.data(), 2 * B);
            UDIT_CUDA_CHECK(cudaGetLastError());
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_x_buf_.data(), latent_out.data(),
                                            total * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(cfg_x_buf_.data() + total, latent_out.data(),
                                            total * sizeof(bf16), cudaMemcpyDeviceToDevice,
                                            ctx_.stream));

            model_.forward(cfg_x_buf_.data(), cfg_t_buf_.data(), cfg_txt_buf_.data(), eff_mask_ptr,
                           2 * B, L, H, W, step_out_, false, false, false, false, false,
                           /*reuse_text_cache=*/true);
            cfg_combine_velocity(ctx_, step_out_.v_pred.data(), step_out_.v_pred.data() + total,
                                 cfg_v_comb_.data(), cfg_scale, total);
            launch_euler_rf_step_from_sched(ctx_, latent_out.data(), cfg_v_comb_.data(),
                                            d_dt_sched_.data(), d_graph_step_.data(), total);
        } else {
            int t_blocks = static_cast<int>(ceil_div(static_cast<size_t>(B), 256ULL));
            fill_f32_from_sched_kernel<<<t_blocks, 256, 0, ctx_.stream>>>(
                t_buf_.data(), d_t_sched_.data(), d_graph_step_.data(), B);
            UDIT_CUDA_CHECK(cudaGetLastError());
            model_.forward(latent_out.data(), t_buf_.data(), txt_hidden, eff_mask_ptr, B, L, H, W,
                           step_out_, false, false, false, false, false,
                           /*reuse_text_cache=*/true);
            launch_euler_rf_step_from_sched(ctx_, latent_out.data(), step_out_.v_pred.data(),
                                            d_dt_sched_.data(), d_graph_step_.data(), total);
        }
        advance_step_idx_kernel<<<1, 1, 0, ctx_.stream>>>(d_graph_step_.data());
        UDIT_CUDA_CHECK(cudaGetLastError());
    };

    auto make_key = [&]() {
        SampleGraphKey k{};
        k.B = B;
        k.L = L;
        k.H = H;
        k.W = W;
        k.use_cfg = use_cfg;
        k.has_mask = has_mask;
        uint32_t cfg_bits = 0;
        if (use_cfg) std::memcpy(&cfg_bits, &cfg_scale, sizeof(uint32_t));
        k.cfg_scale_bits = cfg_bits;
        k.precision = static_cast<int>(cfg.precision);
        k.looped = cfg.looped_dit_v11;
        k.model_epoch = model_.graph_epoch();
        k.ctx_alloc_epoch = ctx_.alloc_epoch;
        k.latent_ptr = latent_out.data();
        k.step_v_pred_ptr = step_out_.v_pred.data();
        k.mask_ptr = eff_mask_ptr;
        k.t_buf_ptr = use_cfg ? cfg_t_buf_.data() : t_buf_.data();
        k.cfg_x_ptr = use_cfg ? cfg_x_buf_.data() : nullptr;
        k.cfg_v_comb_ptr = use_cfg ? cfg_v_comb_.data() : nullptr;
        k.d_t_sched_ptr = d_t_sched_.data();
        k.d_dt_sched_ptr = d_dt_sched_.data();
        k.d_graph_step_ptr = d_graph_step_.data();
        return k;
    };

    const SampleGraphKey cur_key = make_key();
    if (sample_graph_valid_ && sample_graph_key_ == cur_key) {
        for (int k = 0; k < nfe_steps; ++k) {
            UDIT_CUDA_CHECK(cudaGraphLaunch(sample_graph_exec_, ctx_.stream));
        }
    } else {
        invalidate_sample_graph();

        // Execute step 0 eagerly to populate all lazy buffers, weight caches, and cuBLASLt algos
        run_one_step();

        // Capture one reusable denoising step into a CUDA Graph (does not execute on GPU)
        cudaGraph_t graph = nullptr;
        cudaError_t cap_st = cudaStreamBeginCapture(ctx_.stream, cudaStreamCaptureModeThreadLocal);
        if (cap_st == cudaSuccess) {
            try {
                run_one_step();
                cap_st = cudaStreamEndCapture(ctx_.stream, &graph);
            } catch (...) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(ctx_.stream, &dummy);
                if (dummy != nullptr) cudaGraphDestroy(dummy);
                cap_st = cudaErrorUnknown;
            }
        }
        if (cap_st == cudaSuccess && graph != nullptr) {
            cudaError_t inst_st = cudaGraphInstantiate(&sample_graph_exec_, graph, 0);
            cudaGraphDestroy(graph);
            if (inst_st == cudaSuccess && sample_graph_exec_ != nullptr) {
                sample_graph_key_ = make_key();
                sample_graph_valid_ = true;
            } else {
                sample_graph_exec_ = nullptr;
                sample_graph_valid_ = false;
                cudaGetLastError();
            }
        } else {
            if (graph != nullptr) cudaGraphDestroy(graph);
            cudaGetLastError();
        }

        for (int k = 1; k < nfe_steps; ++k) {
            if (sample_graph_valid_) {
                UDIT_CUDA_CHECK(cudaGraphLaunch(sample_graph_exec_, ctx_.stream));
            } else {
                run_one_step();
            }
        }
    }
    ctx_.sync();
}

}  // namespace udit
