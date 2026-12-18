#pragma once

/**
 * @file udit_tensor.h
 * @brief RAII GPU buffers, parameter registry metadata (RFC Section 3 budget groups
 *        and Muon/AdamW routing), and binary .udit checkpoint / .uditshard headers.
 */

#include "udit_common.cuh"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace udit {

/** @brief Lightweight RAII device memory buffer backed by CUDA stream-ordered memory pool. */
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count, cudaStream_t stream = nullptr) { resize(count, stream); }

    ~DeviceBuffer() { free_buf(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_), stream_(other.stream_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
        other.stream_ = nullptr;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            free_buf();
            ptr_ = other.ptr_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            stream_ = other.stream_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
            other.stream_ = nullptr;
        }
        return *this;
    }

    void resize(size_t count, cudaStream_t stream = nullptr) {
        cudaStream_t eff_stream = (stream != nullptr) ? stream : stream_;
        if (count > capacity_) {
            free_buf();
            if (count > 0) {
                size_t bytes = count * sizeof(T);
                stream_ = eff_stream;
                UDIT_CUDA_CHECK(cudaMallocAsync(&ptr_, bytes, stream_));
                capacity_ = count;
            }
        } else if (stream != nullptr && stream_ == nullptr) {
            stream_ = stream;
        }
        size_ = count;
    }

    void bind_stream(cudaStream_t stream) {
        if (stream != nullptr) stream_ = stream;
    }

    void release() { free_buf(); }

    void zero_async(cudaStream_t stream = nullptr) {
        cudaStream_t eff_stream = (stream != nullptr) ? stream : stream_;
        if (ptr_ && size_ > 0) {
            UDIT_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, size_ * sizeof(T), eff_stream));
        }
    }

    void copy_from_host(const T* src, size_t count, cudaStream_t stream = nullptr) {
        cudaStream_t eff_stream = (stream != nullptr) ? stream : stream_;
        resize(count, eff_stream);
        if (count > 0) {
            UDIT_CUDA_CHECK(
                cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, eff_stream));
        }
    }

    void copy_to_host(T* dst, size_t count, cudaStream_t stream = nullptr) const {
        cudaStream_t eff_stream = (stream != nullptr) ? stream : stream_;
        if (count > 0) {
            UDIT_CUDA_CHECK(
                cudaMemcpyAsync(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, eff_stream));
        }
    }

    void copy_from_device(const T* src, size_t count, cudaStream_t stream = nullptr) {
        cudaStream_t eff_stream = (stream != nullptr) ? stream : stream_;
        resize(count, eff_stream);
        if (count > 0) {
            UDIT_CUDA_CHECK(
                cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyDeviceToDevice, eff_stream));
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    size_t bytes() const { return size_ * sizeof(T); }
    bool empty() const { return size_ == 0; }
    cudaStream_t stream() const { return stream_; }

private:
    void free_buf() {
        if (ptr_) {
            cudaFreeAsync(ptr_, stream_);
            ptr_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
    }

    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
    cudaStream_t stream_ = nullptr;
};

/** @brief RAII page-locked host memory buffer for true async DMA H2D/D2H transfers. */
template <typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer() = default;
    explicit PinnedHostBuffer(size_t count) { resize(count); }
    ~PinnedHostBuffer() { free_buf(); }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            free_buf();
            ptr_ = other.ptr_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void resize(size_t count) {
        if (count > capacity_) {
            free_buf();
            if (count > 0) {
                UDIT_CUDA_CHECK(cudaHostAlloc(&ptr_, count * sizeof(T), cudaHostAllocDefault));
                capacity_ = count;
            }
        }
        size_ = count;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }

private:
    void free_buf() {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
    }

    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
};

/** @brief Parameter budget categories matching RFC Section 3 table exactly. */
enum class ModuleGroup : int {
    STEM_AND_OUT = 0,       ///< Input Stem + Output Head (~1.18M)
    DOWN_UP_SKIP = 1,       ///< Downsample + Upsample + Skip Fusion (~4.72M)
    CONVNEXT_ENC_DEC = 2,   ///< 16 ConvNeXt blocks (8+8) (~34.03M)
    CORE_DIT = 3,           ///< 26 Single-Stream DiT blocks + 13 U-Skips (~313.80M)
    TEXT_BRANCH = 4,        ///< Text Proj + AttnPool + 2 Refiner blocks (~26.25M)
    CONDITIONING = 5,       ///< Time MLP + Pool MLP + Shared AdaLN-Single (~10.23M)
    AUX_TRAIN_HEADS = 6,    ///< REPA / Teacher Distill / DMD2 Discriminator (excluded from 0.4B)
};

/** @brief Hybrid optimizer routing matching RFC Section 4.3. */
enum class OptimGroup : int {
    MUON_2D = 0,  ///< 2D projections (Q, K, V, O, SwiGLU, pointwise 1x1) -> Muon NS-5
    ADAMW = 1,    ///< AdaLN, RMSNorm, dw 7x7, Stem/Out, Downsample, Text Proj/Pool, U-Skips, biases
};

/**
 * @brief Registered trainable parameter with BF16 working weights/grads, FP32 master weights,
 *        optimizer state, optional EMA shadow copy, and Muon slice descriptor.
 */
struct ParamTensor {
    std::string name;
    ModuleGroup group = ModuleGroup::CORE_DIT;
    OptimGroup optim = OptimGroup::ADAMW;
    std::vector<int64_t> shape;
    size_t numel = 0;

    // For Muon orthogonalization of concatenated matrices (e.g. Wqkv = 3 slices of [D, D],
    // W_gate_up = 2 slices of [D_ffn, D]): slice along dim 0 before Newton-Schulz.
    int muon_num_slices = 1;
    int muon_rows = 0;
    int muon_cols = 0;

    bool apply_weight_decay = true;
    bool is_zero_init = false;

    DeviceBuffer<bf16> data;        ///< Working BF16 weights on GPU
    DeviceBuffer<bf16> grad;        ///< Accumulated BF16 gradients on GPU
    DeviceBuffer<float> master;     ///< FP32 master weights on GPU
    DeviceBuffer<float> adam_m;     ///< AdamW 1st moment (FP32)
    DeviceBuffer<float> adam_v;     ///< AdamW 2nd moment (FP32)
    DeviceBuffer<bf16> muon_buf;    ///< Muon momentum buffer (BF16 to save VRAM on 8GB GPUs)
    DeviceBuffer<bf16> ema_gpu;     ///< Optional GPU EMA shadow weights (BF16)
    std::vector<float> ema_cpu;     ///< Optional CPU EMA shadow weights (FP32)
};

/** @brief Exact parameter budget summary matching RFC Section 3 table. */
struct BudgetReport {
    size_t stem_and_out = 0;
    size_t down_up_skip = 0;
    size_t convnext_enc_dec = 0;
    size_t core_dit = 0;
    size_t text_branch = 0;
    size_t conditioning = 0;
    size_t aux_train_heads = 0;
    size_t backbone_total = 0;
    size_t muon_params = 0;
    size_t adamw_params = 0;
    double gmac_1024_l256 = 0.0;
    double gmac_1024_l128 = 0.0;
};

// Binary checkpoint header magic ("UDIT04B\0")
constexpr uint64_t UDIT_CKPT_MAGIC = 0x0042343054494455ULL;
constexpr uint32_t UDIT_CKPT_VERSION = 1U;

// Binary dataset shard header magic ("UDSHARD1")
constexpr uint64_t UDIT_SHARD_MAGIC = 0x3144524148534455ULL;
constexpr uint32_t UDIT_SHARD_VERSION = 1U;

}  // namespace udit
