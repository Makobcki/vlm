/**
 * @file optim_losses.cu
 * @brief Rectified Flow shifted Logit-Normal sampling, RF MSE loss, DINOv3 REPA cosine loss,
 *        FLUX.2-klein-4B 64x64 feature distillation loss, DMD2 velocity surrogate loss,
 *        hybrid Muon (Newton-Schulz-5 per logical 2D slice) + vectorized multi-tensor AdamW
 *        optimizer, GPU grad-clip scaling, multi-tensor zeroing, and EMA updates.
 */

#include "udit_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace udit {

namespace {

constexpr size_t kSmallMultiTensorElems = 2048ULL;
constexpr int kMultiTensorBlocks = 512;

// ----------------------------------------------------------------------------
// Warp-shuffle block reductions (for 256-thread / 8-warp CTAs)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float block_reduce_sum_warp(float acc) {
    __shared__ float warp_sums[8];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffff, val, offset);
        }
        return val;
    }
    return 0.0f;
}

__device__ __forceinline__ void block_reduce_sum_3_broadcast(float& a, float& b, float& c) {
    __shared__ float s_a[8];
    __shared__ float s_b[8];
    __shared__ float s_c[8];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffff, a, offset);
        b += __shfl_xor_sync(0xffffffff, b, offset);
        c += __shfl_xor_sync(0xffffffff, c, offset);
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_a[warp_id] = a;
        s_b[warp_id] = b;
        s_c[warp_id] = c;
    }
    __syncthreads();
    int num_warps = blockDim.x >> 5;
    float va = (lane < num_warps) ? s_a[lane] : 0.0f;
    float vb = (lane < num_warps) ? s_b[lane] : 0.0f;
    float vc = (lane < num_warps) ? s_c[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        va += __shfl_xor_sync(0xffffffff, va, offset);
        vb += __shfl_xor_sync(0xffffffff, vb, offset);
        vc += __shfl_xor_sync(0xffffffff, vc, offset);
    }
    a = __shfl_sync(0xffffffff, va, 0);
    b = __shfl_sync(0xffffffff, vb, 0);
    c = __shfl_sync(0xffffffff, vc, 0);
}

// ----------------------------------------------------------------------------
// Rectified Flow sampling, interpolation, losses, Euler step & CFG combine
// ----------------------------------------------------------------------------
__global__ void shifted_logit_normal_kernel(const float* src, float* dst, int B, float alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    float u = src[i];  // standard normal N(0, 1)
    float s = 1.0f / (1.0f + expf(-u));
    float shifted = (alpha * s) / (1.0f + (alpha - 1.0f) * s);
    dst[i] = fminf(fmaxf(shifted, 1e-4f), 1.0f - 1e-4f);
}

__global__ void rect_flow_interpolate_kernel(const bf16* __restrict__ x0,
                                             const bf16* __restrict__ eps,
                                             const float* __restrict__ t, bf16* __restrict__ x_t,
                                             bf16* __restrict__ v_target, int B,
                                             size_t elems_per_sample) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t n_vec = elems_per_sample >> 3;
    size_t tail = n_vec << 3;

    for (int b = blockIdx.y; b < B; b += gridDim.y) {
        float tb = t[b];
        float one_m_tb = 1.0f - tb;
        size_t base = static_cast<size_t>(b) * elems_per_sample;
        const bf16* x0_b = x0 + base;
        const bf16* eps_b = eps + base;
        bf16* xt_b = x_t + base;
        bf16* vt_b = v_target + base;

        bool aligned = ((reinterpret_cast<uintptr_t>(x0_b) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(eps_b) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(xt_b) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(vt_b) & 15ULL) == 0ULL);
        if (aligned) {
            const uint4* x0_v = reinterpret_cast<const uint4*>(x0_b);
            const uint4* eps_v = reinterpret_cast<const uint4*>(eps_b);
            uint4* xt_v = reinterpret_cast<uint4*>(xt_b);
            uint4* vt_v = reinterpret_cast<uint4*>(vt_b);
            for (size_t i = tid; i < n_vec; i += stride) {
                uint4 xv = x0_v[i];
                uint4 ev = eps_v[i];
                uint4 xtv, vtv;
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&ev);
                __nv_bfloat162* xtp = reinterpret_cast<__nv_bfloat162*>(&xtv);
                __nv_bfloat162* vtp = reinterpret_cast<__nv_bfloat162*>(&vtv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 fx = __bfloat1622float2(xp[k]);
                    float2 fe = __bfloat1622float2(ep[k]);
                    xtp[k] = __floats2bfloat162_rn(one_m_tb * fx.x + tb * fe.x,
                                                   one_m_tb * fx.y + tb * fe.y);
                    vtp[k] = __floats2bfloat162_rn(fe.x - fx.x, fe.y - fx.y);
                }
                xt_v[i] = xtv;
                vt_v[i] = vtv;
            }
            for (size_t i = tail + tid; i < elems_per_sample; i += stride) {
                float x0v = __bfloat162float(x0_b[i]);
                float ev = __bfloat162float(eps_b[i]);
                xt_b[i] = __float2bfloat16(one_m_tb * x0v + tb * ev);
                vt_b[i] = __float2bfloat16(ev - x0v);
            }
        } else {
            for (size_t i = tid; i < elems_per_sample; i += stride) {
                float x0v = __bfloat162float(x0_b[i]);
                float ev = __bfloat162float(eps_b[i]);
                xt_b[i] = __float2bfloat16(one_m_tb * x0v + tb * ev);
                vt_b[i] = __float2bfloat16(ev - x0v);
            }
        }
    }
}

template <bool HasGrad, bool Accumulate>
__global__ void mse_loss_fwd_bwd_kernel(const bf16* __restrict__ pred,
                                        const bf16* __restrict__ target, bf16* __restrict__ dpred,
                                        size_t n, float weight, float* __restrict__ loss_mean_out) {
    float local_sum = 0.0f;
    float inv_n = 1.0f / static_cast<float>(n);
    [[maybe_unused]] float grad_coeff = (2.0f * weight) * inv_n;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    bool aligned = ((reinterpret_cast<uintptr_t>(pred) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(target) & 15ULL) == 0ULL) &&
                   (!HasGrad || ((reinterpret_cast<uintptr_t>(dpred) & 15ULL) == 0ULL));

    if (aligned) {
        size_t n_vec = n >> 3;
        const uint4* pred_v = reinterpret_cast<const uint4*>(pred);
        const uint4* tgt_v = reinterpret_cast<const uint4*>(target);
        [[maybe_unused]] uint4* dp_v = HasGrad ? reinterpret_cast<uint4*>(dpred) : nullptr;
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 pv = pred_v[i];
            uint4 tv = tgt_v[i];
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
            const __nv_bfloat162* tp = reinterpret_cast<const __nv_bfloat162*>(&tv);
            [[maybe_unused]] uint4 dv = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HasGrad && Accumulate) {
                dv = dp_v[i];
            }
            [[maybe_unused]] __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(&dv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fp = __bfloat1622float2(pp[k]);
                float2 ft = __bfloat1622float2(tp[k]);
                float dx = fp.x - ft.x;
                float dy = fp.y - ft.y;
                local_sum += dx * dx + dy * dy;
                if constexpr (HasGrad) {
                    float gx = dx * grad_coeff;
                    float gy = dy * grad_coeff;
                    if constexpr (Accumulate) {
                        float2 fd = __bfloat1622float2(dp[k]);
                        gx += fd.x;
                        gy += fd.y;
                    }
                    dp[k] = __floats2bfloat162_rn(gx, gy);
                }
            }
            if constexpr (HasGrad) {
                dp_v[i] = dv;
            }
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            float diff = __bfloat162float(pred[i]) - __bfloat162float(target[i]);
            local_sum += diff * diff;
            if constexpr (HasGrad) {
                float g = diff * grad_coeff;
                if constexpr (Accumulate) g += __bfloat162float(dpred[i]);
                dpred[i] = __float2bfloat16(g);
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            float diff = __bfloat162float(pred[i]) - __bfloat162float(target[i]);
            local_sum += diff * diff;
            if constexpr (HasGrad) {
                float g = diff * grad_coeff;
                if constexpr (Accumulate) g += __bfloat162float(dpred[i]);
                dpred[i] = __float2bfloat16(g);
            }
        }
    }

    float total = block_reduce_sum_warp(local_sum);
    if (threadIdx.x == 0) atomicAdd(loss_mean_out, total * inv_n);
}

/**
 * @brief Per-token cosine distance loss (REPA: mode_mult=1.0; Feature Distill: mode_mult=3.0).
 *        Uses 1-barrier warp-shuffle 3-way reduction + uint4 vectorization.
 */
__global__ void cosine_token_loss_fwd_bwd_kernel(const bf16* __restrict__ pred,
                                                 const bf16* __restrict__ target,
                                                 bf16* __restrict__ dpred, int num_tokens, int D,
                                                 float weight, float mode_mult,
                                                 float* __restrict__ loss_mean_out) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    size_t tok_off = static_cast<size_t>(tok) * D;
    const bf16* pr = pred + tok_off;
    const bf16* tr = target + tok_off;
    bf16* dpr = (dpred != nullptr) ? (dpred + tok_off) : nullptr;

    bool aligned_pt = ((reinterpret_cast<uintptr_t>(pr) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(tr) & 15ULL) == 0ULL);
    int d_vec = D >> 3;
    int d_tail = d_vec << 3;

    float pp = 0.0f, tt = 0.0f, pt = 0.0f;
    if (aligned_pt) {
        const uint4* pr_v = reinterpret_cast<const uint4*>(pr);
        const uint4* tr_v = reinterpret_cast<const uint4*>(tr);
        for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
            uint4 pv = pr_v[i];
            uint4 tv = tr_v[i];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
            const __nv_bfloat162* t2 = reinterpret_cast<const __nv_bfloat162*>(&tv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fp = __bfloat1622float2(p2[k]);
                float2 ft = __bfloat1622float2(t2[k]);
                pp += fp.x * fp.x + fp.y * fp.y;
                tt += ft.x * ft.x + ft.y * ft.y;
                pt += fp.x * ft.x + fp.y * ft.y;
            }
        }
        for (int d = d_tail + threadIdx.x; d < D; d += blockDim.x) {
            float pv = __bfloat162float(pr[d]);
            float tv = __bfloat162float(tr[d]);
            pp += pv * pv;
            tt += tv * tv;
            pt += pv * tv;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float pv = __bfloat162float(pr[d]);
            float tv = __bfloat162float(tr[d]);
            pp += pv * pv;
            tt += tv * tv;
            pt += pv * tv;
        }
    }

    block_reduce_sum_3_broadcast(pp, tt, pt);

    float inv_norm_p = rsqrtf(pp + 1e-8f);
    float inv_norm_t = rsqrtf(tt + 1e-8f);
    float cos_sim = pt * (inv_norm_p * inv_norm_t);
    float inv_num_tokens = 1.0f / static_cast<float>(num_tokens);
    if (threadIdx.x == 0) {
        float tok_loss = mode_mult * (1.0f - cos_sim);
        atomicAdd(loss_mean_out, tok_loss * inv_num_tokens);
    }

    if (dpr == nullptr) return;

    float scale = -(weight * mode_mult) * inv_num_tokens * inv_norm_p;
    bool aligned_all = aligned_pt && ((reinterpret_cast<uintptr_t>(dpr) & 15ULL) == 0ULL);
    if (aligned_all) {
        const uint4* pr_v = reinterpret_cast<const uint4*>(pr);
        const uint4* tr_v = reinterpret_cast<const uint4*>(tr);
        uint4* dpr_v = reinterpret_cast<uint4*>(dpr);
        for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
            uint4 pv = pr_v[i];
            uint4 tv = tr_v[i];
            uint4 dv;
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
            const __nv_bfloat162* t2 = reinterpret_cast<const __nv_bfloat162*>(&tv);
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fp = __bfloat1622float2(p2[k]);
                float2 ft = __bfloat1622float2(t2[k]);
                float gx = scale * (ft.x * inv_norm_t - cos_sim * (fp.x * inv_norm_p));
                float gy = scale * (ft.y * inv_norm_t - cos_sim * (fp.y * inv_norm_p));
                d2[k] = __floats2bfloat162_rn(gx, gy);
            }
            dpr_v[i] = dv;
        }
        for (int d = d_tail + threadIdx.x; d < D; d += blockDim.x) {
            float p_hat = __bfloat162float(pr[d]) * inv_norm_p;
            float t_hat = __bfloat162float(tr[d]) * inv_norm_t;
            dpr[d] = __float2bfloat16(scale * (t_hat - cos_sim * p_hat));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float p_hat = __bfloat162float(pr[d]) * inv_norm_p;
            float t_hat = __bfloat162float(tr[d]) * inv_norm_t;
            dpr[d] = __float2bfloat16(scale * (t_hat - cos_sim * p_hat));
        }
    }
}

__global__ void dmd2_velocity_surrogate_kernel(const bf16* __restrict__ v_real_cfg,
                                               const bf16* __restrict__ v_fake,
                                               const float* __restrict__ t_dmd,
                                               bf16* __restrict__ dx0_hat, int B,
                                               size_t elems_per_sample, float weight,
                                               float* __restrict__ loss_mean_out) {
    float local_sq = 0.0f;
    size_t total = static_cast<size_t>(B) * elems_per_sample;
    float inv_total = 1.0f / static_cast<float>(total);
    float inv_n = weight * inv_total;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t n_vec = elems_per_sample >> 3;
    size_t tail = n_vec << 3;

    for (int b = blockIdx.y; b < B; b += gridDim.y) {
        float tb = t_dmd[b];
        size_t base = static_cast<size_t>(b) * elems_per_sample;
        const bf16* vr_b = v_real_cfg + base;
        const bf16* vf_b = v_fake + base;
        bf16* dx_b = (dx0_hat != nullptr) ? (dx0_hat + base) : nullptr;

        bool aligned = ((reinterpret_cast<uintptr_t>(vr_b) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(vf_b) & 15ULL) == 0ULL) &&
                       (dx_b == nullptr || ((reinterpret_cast<uintptr_t>(dx_b) & 15ULL) == 0ULL));
        if (aligned) {
            const uint4* vr_v = reinterpret_cast<const uint4*>(vr_b);
            const uint4* vf_v = reinterpret_cast<const uint4*>(vf_b);
            uint4* dx_v = reinterpret_cast<uint4*>(dx_b);
            for (size_t i = tid; i < n_vec; i += stride) {
                uint4 vrv = vr_v[i];
                uint4 vfv = vf_v[i];
                uint4 dxv;
                const __nv_bfloat162* vrp = reinterpret_cast<const __nv_bfloat162*>(&vrv);
                const __nv_bfloat162* vfp = reinterpret_cast<const __nv_bfloat162*>(&vfv);
                __nv_bfloat162* dxp = reinterpret_cast<__nv_bfloat162*>(&dxv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 fr = __bfloat1622float2(vrp[k]);
                    float2 ff = __bfloat1622float2(vfp[k]);
                    float gx = tb * (fr.x - ff.x);
                    float gy = tb * (fr.y - ff.y);
                    local_sq += gx * gx + gy * gy;
                    dxp[k] = __floats2bfloat162_rn(gx * inv_n, gy * inv_n);
                }
                if (dx_v != nullptr) dx_v[i] = dxv;
            }
            for (size_t i = tail + tid; i < elems_per_sample; i += stride) {
                float diff = __bfloat162float(vr_b[i]) - __bfloat162float(vf_b[i]);
                float g = tb * diff;
                local_sq += g * g;
                if (dx_b != nullptr) dx_b[i] = __float2bfloat16(g * inv_n);
            }
        } else {
            for (size_t i = tid; i < elems_per_sample; i += stride) {
                float diff = __bfloat162float(vr_b[i]) - __bfloat162float(vf_b[i]);
                float g = tb * diff;
                local_sq += g * g;
                if (dx_b != nullptr) dx_b[i] = __float2bfloat16(g * inv_n);
            }
        }
    }

    float total_sq = block_reduce_sum_warp(local_sq);
    if (threadIdx.x == 0) atomicAdd(loss_mean_out, total_sq * (0.5f * inv_total));
}

__global__ void euler_rf_step_kernel(bf16* __restrict__ x_t, const bf16* __restrict__ v_pred,
                                     float dt, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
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
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            x_t[i] = __float2bfloat16(__bfloat162float(x_t[i]) - dt * __bfloat162float(v_pred[i]));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            x_t[i] = __float2bfloat16(__bfloat162float(x_t[i]) - dt * __bfloat162float(v_pred[i]));
        }
    }
}

__global__ void cfg_combine_kernel(const bf16* __restrict__ v_uncond,
                                   const bf16* __restrict__ v_cond, bf16* __restrict__ v_out,
                                   float cfg_scale, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<uintptr_t>(v_uncond) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(v_cond) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(v_out) & 15ULL) == 0ULL);
    if (aligned) {
        size_t n_vec = n >> 3;
        const uint4* vu_ptr = reinterpret_cast<const uint4*>(v_uncond);
        const uint4* vc_ptr = reinterpret_cast<const uint4*>(v_cond);
        uint4* vo_ptr = reinterpret_cast<uint4*>(v_out);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 vuv = vu_ptr[i];
            uint4 vcv = vc_ptr[i];
            uint4 vov;
            const __nv_bfloat162* vup = reinterpret_cast<const __nv_bfloat162*>(&vuv);
            const __nv_bfloat162* vcp = reinterpret_cast<const __nv_bfloat162*>(&vcv);
            __nv_bfloat162* vop = reinterpret_cast<__nv_bfloat162*>(&vov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fu = __bfloat1622float2(vup[k]);
                float2 fc = __bfloat1622float2(vcp[k]);
                vop[k] = __floats2bfloat162_rn(fu.x + cfg_scale * (fc.x - fu.x),
                                               fu.y + cfg_scale * (fc.y - fu.y));
            }
            vo_ptr[i] = vov;
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            float vu = __bfloat162float(v_uncond[i]);
            float vc = __bfloat162float(v_cond[i]);
            v_out[i] = __float2bfloat16(vu + cfg_scale * (vc - vu));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            float vu = __bfloat162float(v_uncond[i]);
            float vc = __bfloat162float(v_cond[i]);
            v_out[i] = __float2bfloat16(vu + cfg_scale * (vc - vu));
        }
    }
}

// ----------------------------------------------------------------------------
// GPU grad-clip scale, multi-tensor zero, and vectorized grad-norm squared
// ----------------------------------------------------------------------------
__global__ void compute_grad_clip_scale_kernel(const float* __restrict__ d_norm_sq, float max_norm,
                                               float inv_accum_scale,
                                               float* __restrict__ d_grad_scale_out) {
    float nsq = *d_norm_sq;
    if (!isfinite(nsq)) {
        *d_grad_scale_out = 0.0f;
        return;
    }
    float norm = sqrtf(nsq < 0.0f ? 0.0f : nsq) * inv_accum_scale;
    float clip = (max_norm > 0.0f && norm > max_norm) ? (max_norm / (norm + 1e-6f)) : 1.0f;
    *d_grad_scale_out = clip * inv_accum_scale;
}

__global__ void zero_tensors_multi_kernel(const TensorSpan* __restrict__ spans, int num_spans) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
    const bf16 zero_b = __float2bfloat16(0.0f);

    for (int t = 0; t < num_spans; ++t) {
        size_t n = spans[t].n;
        if (n == 0) continue;
        size_t local_tid = tid;
        size_t local_stride = stride;
        if (n <= kSmallMultiTensorElems) {
            if ((static_cast<unsigned>(t) % gridDim.x) != blockIdx.x) continue;
            local_tid = threadIdx.x;
            local_stride = blockDim.x;
        }
        bf16* dst = spans[t].dst;
        if (dst == nullptr) continue;

        if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
            size_t n_vec = n >> 3;
            uint4* dst_v = reinterpret_cast<uint4*>(dst);
            for (size_t i = local_tid; i < n_vec; i += local_stride) {
                dst_v[i] = zero_v;
            }
            size_t tail = n_vec << 3;
            for (size_t i = tail + local_tid; i < n; i += local_stride) {
                dst[i] = zero_b;
            }
        } else {
            for (size_t i = local_tid; i < n; i += local_stride) {
                dst[i] = zero_b;
            }
        }
    }
}

__global__ void grad_norm_sq_kernel(const bf16* __restrict__ g, size_t n,
                                    float* __restrict__ out_sum) {
    float acc = 0.0f;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if ((reinterpret_cast<uintptr_t>(g) & 15ULL) == 0ULL) {
        size_t n_vec = n >> 3;
        const uint4* g_vec = reinterpret_cast<const uint4*>(g);
        for (size_t i = idx; i < n_vec; i += stride) {
            uint4 v = g_vec[i];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                acc += f.x * f.x + f.y * f.y;
            }
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + idx; i < n; i += stride) {
            float v = __bfloat162float(g[i]);
            acc += v * v;
        }
    } else {
        for (size_t i = idx; i < n; i += stride) {
            float v = __bfloat162float(g[i]);
            acc += v * v;
        }
    }
    float total = block_reduce_sum_warp(acc);
    if (threadIdx.x == 0) atomicAdd(out_sum, total);
}

__global__ void grad_norm_sq_multi_kernel(const TensorSpan* __restrict__ spans, int num_spans,
                                          float* __restrict__ out_sum) {
    float acc = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (int t = 0; t < num_spans; ++t) {
        size_t n = spans[t].n;
        if (n == 0) continue;
        size_t local_tid = tid;
        size_t local_stride = stride;
        if (n <= kSmallMultiTensorElems) {
            if ((static_cast<unsigned>(t) % gridDim.x) != blockIdx.x) continue;
            local_tid = threadIdx.x;
            local_stride = blockDim.x;
        }
        const bf16* g = spans[t].src;
        if (g == nullptr) continue;

        if ((reinterpret_cast<uintptr_t>(g) & 15ULL) == 0ULL) {
            size_t n_vec = n >> 3;
            const uint4* g_vec = reinterpret_cast<const uint4*>(g);
            for (size_t i = local_tid; i < n_vec; i += local_stride) {
                uint4 v = g_vec[i];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(p2[k]);
                    acc += f.x * f.x + f.y * f.y;
                }
            }
            size_t tail = n_vec << 3;
            for (size_t i = tail + local_tid; i < n; i += local_stride) {
                float v = __bfloat162float(g[i]);
                acc += v * v;
            }
        } else {
            for (size_t i = local_tid; i < n; i += local_stride) {
                float v = __bfloat162float(g[i]);
                acc += v * v;
            }
        }
    }
    float total = block_reduce_sum_warp(acc);
    if (threadIdx.x == 0) atomicAdd(out_sum, total);
}

// ----------------------------------------------------------------------------
// Vectorized AdamW step (single-tensor & multi-tensor, FP32 master + m/v -> BF16)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void adamw_elem_update(float& p, float& m, float& v, float g_raw,
                                                  float grad_scale, float beta1, float one_m_b1,
                                                  float beta2, float one_m_b2, float step_size,
                                                  float inv_bc2, float decay_mul, float eps) {
    float g = g_raw * grad_scale;
    m = beta1 * m + one_m_b1 * g;
    v = beta2 * v + one_m_b2 * g * g;
    p = p * decay_mul - step_size * m / (sqrtf(v * inv_bc2) + eps);
}

__device__ __forceinline__ void adamw_span_update(bf16* param_bf16, float* master_f32,
                                                  const bf16* grad_bf16, float* m_f32, float* v_f32,
                                                  size_t n, float beta1, float one_m_b1,
                                                  float beta2, float one_m_b2, float step_size,
                                                  float inv_bc2, float decay_mul, float eps,
                                                  float grad_scale, size_t local_tid,
                                                  size_t local_stride) {
    bool aligned = ((reinterpret_cast<uintptr_t>(master_f32) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(m_f32) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(v_f32) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(param_bf16) & 7ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(grad_bf16) & 7ULL) == 0ULL);

    if (aligned) {
        size_t n_vec = n >> 2;
        float4* master_v = reinterpret_cast<float4*>(master_f32);
        float4* m_v = reinterpret_cast<float4*>(m_f32);
        float4* v_v = reinterpret_cast<float4*>(v_f32);
        uint2* param_v = reinterpret_cast<uint2*>(param_bf16);
        const uint2* grad_v = reinterpret_cast<const uint2*>(grad_bf16);

        for (size_t i = local_tid; i < n_vec; i += local_stride) {
            uint2 gv = grad_v[i];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            float2 g01 = __bfloat1622float2(gp[0]);
            float2 g23 = __bfloat1622float2(gp[1]);

            float4 mv = m_v[i];
            float4 vv = v_v[i];
            float4 pv = master_v[i];

            adamw_elem_update(pv.x, mv.x, vv.x, g01.x, grad_scale, beta1, one_m_b1, beta2, one_m_b2,
                              step_size, inv_bc2, decay_mul, eps);
            adamw_elem_update(pv.y, mv.y, vv.y, g01.y, grad_scale, beta1, one_m_b1, beta2, one_m_b2,
                              step_size, inv_bc2, decay_mul, eps);
            adamw_elem_update(pv.z, mv.z, vv.z, g23.x, grad_scale, beta1, one_m_b1, beta2, one_m_b2,
                              step_size, inv_bc2, decay_mul, eps);
            adamw_elem_update(pv.w, mv.w, vv.w, g23.y, grad_scale, beta1, one_m_b1, beta2, one_m_b2,
                              step_size, inv_bc2, decay_mul, eps);

            m_v[i] = mv;
            v_v[i] = vv;
            master_v[i] = pv;

            uint2 out_p;
            __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&out_p);
            pp[0] = __floats2bfloat162_rn(pv.x, pv.y);
            pp[1] = __floats2bfloat162_rn(pv.z, pv.w);
            param_v[i] = out_p;
        }
        size_t tail = n_vec << 2;
        for (size_t i = tail + local_tid; i < n; i += local_stride) {
            float p = master_f32[i];
            float m = m_f32[i];
            float v = v_f32[i];
            adamw_elem_update(p, m, v, __bfloat162float(grad_bf16[i]), grad_scale, beta1, one_m_b1,
                              beta2, one_m_b2, step_size, inv_bc2, decay_mul, eps);
            m_f32[i] = m;
            v_f32[i] = v;
            master_f32[i] = p;
            param_bf16[i] = __float2bfloat16(p);
        }
    } else {
        for (size_t i = local_tid; i < n; i += local_stride) {
            float p = master_f32[i];
            float m = m_f32[i];
            float v = v_f32[i];
            adamw_elem_update(p, m, v, __bfloat162float(grad_bf16[i]), grad_scale, beta1, one_m_b1,
                              beta2, one_m_b2, step_size, inv_bc2, decay_mul, eps);
            m_f32[i] = m;
            v_f32[i] = v;
            master_f32[i] = p;
            param_bf16[i] = __float2bfloat16(p);
        }
    }
}

__global__ void adamw_step_kernel(bf16* __restrict__ param_bf16, float* __restrict__ master_f32,
                                  const bf16* __restrict__ grad_bf16, float* __restrict__ m_f32,
                                  float* __restrict__ v_f32, size_t n, float beta1, float one_m_b1,
                                  float beta2, float one_m_b2, float step_size, float inv_bc2,
                                  float decay_mul, float eps, float grad_scale) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    adamw_span_update(param_bf16, master_f32, grad_bf16, m_f32, v_f32, n, beta1, one_m_b1, beta2,
                      one_m_b2, step_size, inv_bc2, decay_mul, eps, grad_scale, tid, stride);
}

__global__ void adamw_step_multi_kernel(const AdamWParamDesc* __restrict__ descs, int num_descs,
                                        float lr, float beta1, float one_m_b1, float beta2,
                                        float one_m_b2, float step_size, float inv_bc2, float eps,
                                        const float* __restrict__ d_grad_scale) {
    float grad_scale = (d_grad_scale != nullptr) ? *d_grad_scale : 1.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (int t = 0; t < num_descs; ++t) {
        size_t n = descs[t].n;
        if (n == 0) continue;
        size_t local_tid = tid;
        size_t local_stride = stride;
        if (n <= kSmallMultiTensorElems) {
            if ((static_cast<unsigned>(t) % gridDim.x) != blockIdx.x) continue;
            local_tid = threadIdx.x;
            local_stride = blockDim.x;
        }
        const AdamWParamDesc desc = descs[t];
        float decay_mul = 1.0f - lr * desc.wd;
        adamw_span_update(desc.param_bf16, desc.master_f32, desc.grad_bf16, desc.m_f32, desc.v_f32,
                          n, beta1, one_m_b1, beta2, one_m_b2, step_size, inv_bc2, decay_mul, eps,
                          grad_scale, local_tid, local_stride);
    }
}

// ----------------------------------------------------------------------------
// Batched & tiled Muon Newton-Schulz-5 helpers
// ----------------------------------------------------------------------------
__global__ void muon_batched_momentum_nesterov_kernel(const MuonSliceDesc* __restrict__ slices,
                                                      bf16* __restrict__ u_out_base,
                                                      size_t slice_elems, float mu,
                                                      float grad_scale_val,
                                                      const float* __restrict__ d_grad_scale,
                                                      float* __restrict__ norm_sq_arr) {
    int s = blockIdx.y;
    const MuonSliceDesc desc = slices[s];
    bf16* mom = desc.momentum_bf16;
    const bf16* grad = desc.grad_bf16;
    bf16* u_out = u_out_base + static_cast<size_t>(s) * slice_elems;
    float grad_scale = (d_grad_scale != nullptr) ? *d_grad_scale : grad_scale_val;

    float acc = 0.0f;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<uintptr_t>(mom) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(grad) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(u_out) & 15ULL) == 0ULL);

    if (aligned) {
        size_t n_vec = slice_elems >> 3;
        uint4* mom_v = reinterpret_cast<uint4*>(mom);
        const uint4* grad_v = reinterpret_cast<const uint4*>(grad);
        uint4* u_v = reinterpret_cast<uint4*>(u_out);
        for (size_t i = idx; i < n_vec; i += stride) {
            uint4 mv = mom_v[i];
            uint4 gv = grad_v[i];
            uint4 uv;
            __nv_bfloat162* mp = reinterpret_cast<__nv_bfloat162*>(&mv);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            __nv_bfloat162* up = reinterpret_cast<__nv_bfloat162*>(&uv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 mf = __bfloat1622float2(mp[k]);
                float2 gf = __bfloat1622float2(gp[k]);
                float gx = gf.x * grad_scale;
                float gy = gf.y * grad_scale;
                float mx = mu * mf.x + gx;
                float my = mu * mf.y + gy;
                float ux = mu * mx + gx;
                float uy = mu * my + gy;
                mp[k] = __floats2bfloat162_rn(mx, my);
                up[k] = __floats2bfloat162_rn(ux, uy);
                acc += ux * ux + uy * uy;
            }
            mom_v[i] = mv;
            u_v[i] = uv;
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + idx; i < slice_elems; i += stride) {
            float g = __bfloat162float(grad[i]) * grad_scale;
            float m = mu * __bfloat162float(mom[i]) + g;
            mom[i] = __float2bfloat16(m);
            float u = mu * m + g;
            u_out[i] = __float2bfloat16(u);
            acc += u * u;
        }
    } else {
        for (size_t i = idx; i < slice_elems; i += stride) {
            float g = __bfloat162float(grad[i]) * grad_scale;
            float m = mu * __bfloat162float(mom[i]) + g;
            mom[i] = __float2bfloat16(m);
            float u = mu * m + g;
            u_out[i] = __float2bfloat16(u);
            acc += u * u;
        }
    }

    float total = block_reduce_sum_warp(acc);
    if (threadIdx.x == 0) atomicAdd(norm_sq_arr + s, total);
}

__global__ void muon_batched_normalize_copy_kernel(const bf16* __restrict__ u_base,
                                                   bf16* __restrict__ x_base, size_t slice_elems,
                                                   const float* __restrict__ norm_sq_arr) {
    int s = blockIdx.y;
    float inv_norm = rsqrtf(norm_sq_arr[s] + 1e-12f);
    const bf16* u = u_base + static_cast<size_t>(s) * slice_elems;
    bf16* x = x_base + static_cast<size_t>(s) * slice_elems;

    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<uintptr_t>(u) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL);

    if (aligned) {
        size_t n_vec = slice_elems >> 3;
        const uint4* u_v = reinterpret_cast<const uint4*>(u);
        uint4* x_v = reinterpret_cast<uint4*>(x);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 uv = u_v[i];
            __nv_bfloat162* up = reinterpret_cast<__nv_bfloat162*>(&uv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fu = __bfloat1622float2(up[k]);
                up[k] = __floats2bfloat162_rn(fu.x * inv_norm, fu.y * inv_norm);
            }
            x_v[i] = uv;
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < slice_elems; i += stride) {
            x[i] = __float2bfloat16(__bfloat162float(u[i]) * inv_norm);
        }
    } else {
        for (size_t i = tid; i < slice_elems; i += stride) {
            x[i] = __float2bfloat16(__bfloat162float(u[i]) * inv_norm);
        }
    }
}

/**
 * @brief High-occupancy tiled normalize + transpose: u[G, rows, cols] -> x[G, cols, rows].
 *        Uses dim3(32, 8) (256 threads/CTA, 4 rows/thread) and tile[32][34] (0 SMEM bank conflicts).
 */
__global__ void muon_batched_normalize_transpose_tiled_kernel(
    const bf16* __restrict__ u_base, bf16* __restrict__ x_base, int rows, int cols,
    const float* __restrict__ norm_sq_arr) {
    __shared__ bf16 tile[32][34];
    int s = blockIdx.z;
    size_t slice_elems = static_cast<size_t>(rows) * cols;
    const bf16* u = u_base + static_cast<size_t>(s) * slice_elems;
    bf16* x = x_base + static_cast<size_t>(s) * slice_elems;
    float inv_norm = rsqrtf(norm_sq_arr[s] + 1e-12f);

    int tile_c = blockIdx.x * 32;
    int tile_r = blockIdx.y * 32;
    int c = tile_c + threadIdx.x;
    int r_base = tile_r + threadIdx.y;
    int out_c = tile_r + threadIdx.x;
    int out_r_base = tile_c + threadIdx.y;

    if (tile_c + 32 <= cols && tile_r + 32 <= rows) {
        size_t base_in = static_cast<size_t>(r_base) * cols + c;
        size_t stride_in = static_cast<size_t>(8) * cols;
        bf16 u0 = u[base_in];
        bf16 u1 = u[base_in + stride_in];
        bf16 u2 = u[base_in + stride_in * 2];
        bf16 u3 = u[base_in + stride_in * 3];

        tile[threadIdx.y + 0][threadIdx.x] = __float2bfloat16(__bfloat162float(u0) * inv_norm);
        tile[threadIdx.y + 8][threadIdx.x] = __float2bfloat16(__bfloat162float(u1) * inv_norm);
        tile[threadIdx.y + 16][threadIdx.x] = __float2bfloat16(__bfloat162float(u2) * inv_norm);
        tile[threadIdx.y + 24][threadIdx.x] = __float2bfloat16(__bfloat162float(u3) * inv_norm);
        __syncthreads();

        size_t base_out = static_cast<size_t>(out_r_base) * rows + out_c;
        size_t stride_out = static_cast<size_t>(8) * rows;
        x[base_out] = tile[threadIdx.x][threadIdx.y + 0];
        x[base_out + stride_out] = tile[threadIdx.x][threadIdx.y + 8];
        x[base_out + stride_out * 2] = tile[threadIdx.x][threadIdx.y + 16];
        x[base_out + stride_out * 3] = tile[threadIdx.x][threadIdx.y + 24];
    } else {
        if (c < cols) {
#pragma unroll
            for (int j = 0; j < 32; j += 8) {
                int r = r_base + j;
                if (r < rows) {
                    tile[threadIdx.y + j][threadIdx.x] = __float2bfloat16(
                        __bfloat162float(u[static_cast<size_t>(r) * cols + c]) * inv_norm);
                }
            }
        }
        __syncthreads();

        if (out_c < rows) {
#pragma unroll
            for (int j = 0; j < 32; j += 8) {
                int out_r = out_r_base + j;
                if (out_r < cols) {
                    x[static_cast<size_t>(out_r) * rows + out_c] =
                        tile[threadIdx.x][threadIdx.y + j];
                }
            }
        }
    }
}

__global__ void muon_lincomb_bf16_kernel(const bf16* __restrict__ A, const bf16* __restrict__ A2,
                                         bf16* __restrict__ B, float b_coef, float c_coef,
                                         size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<uintptr_t>(A) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(A2) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(B) & 15ULL) == 0ULL);

    if (aligned) {
        size_t n_vec = n >> 3;
        const uint4* a_v = reinterpret_cast<const uint4*>(A);
        const uint4* a2_v = reinterpret_cast<const uint4*>(A2);
        uint4* b_v = reinterpret_cast<uint4*>(B);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 av = a_v[i];
            uint4 a2v = a2_v[i];
            __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&av);
            const __nv_bfloat162* a2p = reinterpret_cast<const __nv_bfloat162*>(&a2v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fa = __bfloat1622float2(ap[k]);
                float2 fa2 = __bfloat1622float2(a2p[k]);
                ap[k] = __floats2bfloat162_rn(b_coef * fa.x + c_coef * fa2.x,
                                              b_coef * fa.y + c_coef * fa2.y);
            }
            b_v[i] = av;
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            B[i] = __float2bfloat16(b_coef * __bfloat162float(A[i]) +
                                    c_coef * __bfloat162float(A2[i]));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            B[i] = __float2bfloat16(b_coef * __bfloat162float(A[i]) +
                                    c_coef * __bfloat162float(A2[i]));
        }
    }
}

__global__ void muon_batched_apply_copy_kernel(const MuonSliceDesc* __restrict__ slices,
                                               const bf16* __restrict__ x_orth_base,
                                               size_t slice_elems, float lr, float aspect_scale) {
    int s = blockIdx.y;
    const MuonSliceDesc desc = slices[s];
    bf16* param_bf16 = desc.param_bf16;
    float* master_f32 = desc.master_f32;
    const bf16* x_orth = x_orth_base + static_cast<size_t>(s) * slice_elems;
    float decay_mul = 1.0f - lr * desc.wd;
    float step_mul = lr * aspect_scale;

    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<uintptr_t>(param_bf16) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(master_f32) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(x_orth) & 15ULL) == 0ULL);

    if (aligned) {
        size_t n_vec = slice_elems >> 3;
        const uint4* x_v = reinterpret_cast<const uint4*>(x_orth);
        float4* m_v = reinterpret_cast<float4*>(master_f32);
        uint4* p_v = reinterpret_cast<uint4*>(param_bf16);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 xv = x_v[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float4 m0 = m_v[i * 2];
            float4 m1 = m_v[i * 2 + 1];
            float2 u0 = __bfloat1622float2(xp[0]);
            float2 u1 = __bfloat1622float2(xp[1]);
            float2 u2 = __bfloat1622float2(xp[2]);
            float2 u3 = __bfloat1622float2(xp[3]);

            m0.x = m0.x * decay_mul - step_mul * u0.x;
            m0.y = m0.y * decay_mul - step_mul * u0.y;
            m0.z = m0.z * decay_mul - step_mul * u1.x;
            m0.w = m0.w * decay_mul - step_mul * u1.y;
            m1.x = m1.x * decay_mul - step_mul * u2.x;
            m1.y = m1.y * decay_mul - step_mul * u2.y;
            m1.z = m1.z * decay_mul - step_mul * u3.x;
            m1.w = m1.w * decay_mul - step_mul * u3.y;
            m_v[i * 2] = m0;
            m_v[i * 2 + 1] = m1;

            uint4 pv;
            __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pv);
            pp[0] = __floats2bfloat162_rn(m0.x, m0.y);
            pp[1] = __floats2bfloat162_rn(m0.z, m0.w);
            pp[2] = __floats2bfloat162_rn(m1.x, m1.y);
            pp[3] = __floats2bfloat162_rn(m1.z, m1.w);
            p_v[i] = pv;
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < slice_elems; i += stride) {
            float p = master_f32[i] * decay_mul - step_mul * __bfloat162float(x_orth[i]);
            master_f32[i] = p;
            param_bf16[i] = __float2bfloat16(p);
        }
    } else {
        for (size_t i = tid; i < slice_elems; i += stride) {
            float p = master_f32[i] * decay_mul - step_mul * __bfloat162float(x_orth[i]);
            master_f32[i] = p;
            param_bf16[i] = __float2bfloat16(p);
        }
    }
}

/**
 * @brief High-occupancy tiled un-transpose + master/param update: x_orth[G, cols, rows] -> param[rows, cols].
 *        Uses dim3(32, 8) (256 threads/CTA, 4 rows/thread) and tile[32][34] (0 SMEM bank conflicts).
 */
__global__ void muon_batched_apply_transpose_tiled_kernel(const MuonSliceDesc* __restrict__ slices,
                                                          const bf16* __restrict__ x_orth_base,
                                                          int rows, int cols, float lr,
                                                          float aspect_scale) {
    __shared__ bf16 tile[32][34];
    int s = blockIdx.z;
    const MuonSliceDesc desc = slices[s];
    size_t slice_elems = static_cast<size_t>(rows) * cols;
    const bf16* x_orth = x_orth_base + static_cast<size_t>(s) * slice_elems;
    float* master_f32 = desc.master_f32;
    bf16* param_bf16 = desc.param_bf16;
    float decay_mul = 1.0f - lr * desc.wd;
    float step_mul = lr * aspect_scale;

    int tile_c = blockIdx.x * 32;
    int tile_r = blockIdx.y * 32;
    int r_in = tile_r + threadIdx.x;
    int c_in_base = tile_c + threadIdx.y;
    int c_out = tile_c + threadIdx.x;
    int r_out_base = tile_r + threadIdx.y;

    if (tile_c + 32 <= cols && tile_r + 32 <= rows) {
        size_t base_in = static_cast<size_t>(c_in_base) * rows + r_in;
        size_t stride_in = static_cast<size_t>(8) * rows;
        bf16 v0 = x_orth[base_in];
        bf16 v1 = x_orth[base_in + stride_in];
        bf16 v2 = x_orth[base_in + stride_in * 2];
        bf16 v3 = x_orth[base_in + stride_in * 3];

        tile[threadIdx.y + 0][threadIdx.x] = v0;
        tile[threadIdx.y + 8][threadIdx.x] = v1;
        tile[threadIdx.y + 16][threadIdx.x] = v2;
        tile[threadIdx.y + 24][threadIdx.x] = v3;
        __syncthreads();

        float u0 = __bfloat162float(tile[threadIdx.x][threadIdx.y + 0]);
        float u1 = __bfloat162float(tile[threadIdx.x][threadIdx.y + 8]);
        float u2 = __bfloat162float(tile[threadIdx.x][threadIdx.y + 16]);
        float u3 = __bfloat162float(tile[threadIdx.x][threadIdx.y + 24]);

        size_t base_out = static_cast<size_t>(r_out_base) * cols + c_out;
        size_t stride_out = static_cast<size_t>(8) * cols;
        float m0 = master_f32[base_out];
        float m1 = master_f32[base_out + stride_out];
        float m2 = master_f32[base_out + stride_out * 2];
        float m3 = master_f32[base_out + stride_out * 3];

        m0 = m0 * decay_mul - step_mul * u0;
        m1 = m1 * decay_mul - step_mul * u1;
        m2 = m2 * decay_mul - step_mul * u2;
        m3 = m3 * decay_mul - step_mul * u3;

        master_f32[base_out] = m0;
        master_f32[base_out + stride_out] = m1;
        master_f32[base_out + stride_out * 2] = m2;
        master_f32[base_out + stride_out * 3] = m3;

        param_bf16[base_out] = __float2bfloat16(m0);
        param_bf16[base_out + stride_out] = __float2bfloat16(m1);
        param_bf16[base_out + stride_out * 2] = __float2bfloat16(m2);
        param_bf16[base_out + stride_out * 3] = __float2bfloat16(m3);
    } else {
        if (r_in < rows) {
#pragma unroll
            for (int j = 0; j < 32; j += 8) {
                int c_in = c_in_base + j;
                if (c_in < cols) {
                    tile[threadIdx.y + j][threadIdx.x] =
                        x_orth[static_cast<size_t>(c_in) * rows + r_in];
                }
            }
        }
        __syncthreads();

        if (c_out < cols) {
#pragma unroll
            for (int j = 0; j < 32; j += 8) {
                int r_out = r_out_base + j;
                if (r_out < rows) {
                    size_t idx = static_cast<size_t>(r_out) * cols + c_out;
                    float upd = __bfloat162float(tile[threadIdx.x][threadIdx.y + j]);
                    float p = master_f32[idx] * decay_mul - step_mul * upd;
                    master_f32[idx] = p;
                    param_bf16[idx] = __float2bfloat16(p);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// EMA update kernels (single & multi-tensor with small-tensor block dispatch)
// ----------------------------------------------------------------------------
__global__ void ema_update_kernel(bf16* __restrict__ ema, const bf16* __restrict__ param, size_t n,
                                  float decay) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float one_m = 1.0f - decay;
    bool aligned = ((reinterpret_cast<uintptr_t>(ema) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(param) & 15ULL) == 0ULL);

    if (aligned) {
        size_t n_vec = n >> 3;
        uint4* ev_ptr = reinterpret_cast<uint4*>(ema);
        const uint4* pv_ptr = reinterpret_cast<const uint4*>(param);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 ev = ev_ptr[i];
            uint4 pv = pv_ptr[i];
            __nv_bfloat162* ep = reinterpret_cast<__nv_bfloat162*>(&ev);
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fe = __bfloat1622float2(ep[k]);
                float2 fp = __bfloat1622float2(pp[k]);
                ep[k] =
                    __floats2bfloat162_rn(decay * fe.x + one_m * fp.x, decay * fe.y + one_m * fp.y);
            }
            ev_ptr[i] = ev;
        }
        size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            ema[i] = __float2bfloat16(decay * __bfloat162float(ema[i]) +
                                      one_m * __bfloat162float(param[i]));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            ema[i] = __float2bfloat16(decay * __bfloat162float(ema[i]) +
                                      one_m * __bfloat162float(param[i]));
        }
    }
}

__global__ void ema_update_multi_kernel(const TensorSpan* __restrict__ spans, int num_spans,
                                        float decay) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float one_m = 1.0f - decay;

    for (int t = 0; t < num_spans; ++t) {
        size_t n = spans[t].n;
        if (n == 0) continue;
        size_t local_tid = tid;
        size_t local_stride = stride;
        if (n <= kSmallMultiTensorElems) {
            if ((static_cast<unsigned>(t) % gridDim.x) != blockIdx.x) continue;
            local_tid = threadIdx.x;
            local_stride = blockDim.x;
        }
        bf16* ema = spans[t].dst;
        const bf16* param = spans[t].src;
        if (ema == nullptr || param == nullptr) continue;

        bool aligned = ((reinterpret_cast<uintptr_t>(ema) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(param) & 15ULL) == 0ULL);
        if (aligned) {
            size_t n_vec = n >> 3;
            uint4* ev_ptr = reinterpret_cast<uint4*>(ema);
            const uint4* pv_ptr = reinterpret_cast<const uint4*>(param);
            for (size_t i = local_tid; i < n_vec; i += local_stride) {
                uint4 ev = ev_ptr[i];
                uint4 pv = pv_ptr[i];
                __nv_bfloat162* ep = reinterpret_cast<__nv_bfloat162*>(&ev);
                const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 fe = __bfloat1622float2(ep[k]);
                    float2 fp = __bfloat1622float2(pp[k]);
                    ep[k] = __floats2bfloat162_rn(decay * fe.x + one_m * fp.x,
                                                  decay * fe.y + one_m * fp.y);
                }
                ev_ptr[i] = ev;
            }
            size_t tail = n_vec << 3;
            for (size_t i = tail + local_tid; i < n; i += local_stride) {
                ema[i] = __float2bfloat16(decay * __bfloat162float(ema[i]) +
                                          one_m * __bfloat162float(param[i]));
            }
        } else {
            for (size_t i = local_tid; i < n; i += local_stride) {
                ema[i] = __float2bfloat16(decay * __bfloat162float(ema[i]) +
                                          one_m * __bfloat162float(param[i]));
            }
        }
    }
}

void muon_ns5_batched_group_impl(CudaContext& ctx, const MuonSliceDesc* host_slices_opt,
                                 const MuonSliceDesc* d_slices_opt, int num_slices, int rows,
                                 int cols, float lr, float momentum, int ns_steps,
                                 float grad_scale_val, const float* d_grad_scale) {
    if (num_slices <= 0 || rows <= 0 || cols <= 0) return;

    size_t slice_elems = static_cast<size_t>(rows) * cols;
    bool transpose = (rows > cols);
    int r_ns = transpose ? cols : rows;
    int c_ns = transpose ? rows : cols;
    size_t gram_elems = static_cast<size_t>(r_ns) * r_ns;
    size_t per_slice_elems = 3 * slice_elems + 3 * gram_elems;

    // Keep Muon scratch bounded (~48 MB max) for 8 GiB GPUs while batching up to 32 slices
    constexpr size_t kMaxScratchElems = 24ULL * 1024ULL * 1024ULL;  // 48 MB in BF16
    int max_batch = static_cast<int>(std::max<size_t>(1ULL, kMaxScratchElems / per_slice_elems));
    max_batch = std::min(max_batch, 32);

    int max_chunk = std::min(num_slices, max_batch);
    ctx.ensure_muon_scratch(static_cast<size_t>(max_chunk) * per_slice_elems + 64ULL);

    constexpr float kA = 3.4445f;
    constexpr float kB = -4.7750f;
    constexpr float kC = 2.0315f;
    float aspect_scale = sqrtf(fmaxf(1.0f, static_cast<float>(rows) / static_cast<float>(cols)));

    // Use Blackwell MXFP8 for large aligned matrices; smaller matrices use strided-batched BF16
    // to avoid per-slice launch and quantization overhead.
    bool use_mxfp8 = ctx.is_blackwell_sm120() && (r_ns >= 512) && (c_ns >= 512) &&
                     (r_ns % 128 == 0) && (c_ns % 128 == 0);
    float* norm_sq_arr = ctx.muon_norm_sq_ptr();

    for (int base = 0; base < num_slices; base += max_batch) {
        int G = std::min(max_batch, num_slices - base);
        const MuonSliceDesc* d_slices = nullptr;
        if (d_slices_opt != nullptr) {
            d_slices = d_slices_opt + base;
        } else {
            size_t desc_bytes = static_cast<size_t>(G) * sizeof(MuonSliceDesc);
            auto* d_tmp =
                reinterpret_cast<MuonSliceDesc*>(ctx.ensure_multitensor_scratch(desc_bytes));
            UDIT_CUDA_CHECK(cudaMemcpyAsync(d_tmp, host_slices_opt + base, desc_bytes,
                                            cudaMemcpyHostToDevice, ctx.stream));
            d_slices = d_tmp;
        }

        size_t slice_buf_elems = (static_cast<size_t>(G) * slice_elems + 7ULL) & ~7ULL;
        size_t gram_buf_elems = (static_cast<size_t>(G) * gram_elems + 7ULL) & ~7ULL;
        bf16* u_buf = ctx.muon_scratch;
        bf16* x_cur = u_buf + slice_buf_elems;
        bf16* x_next = x_cur + slice_buf_elems;
        bf16* A = x_next + slice_buf_elems;
        bf16* A2 = A + gram_buf_elems;
        bf16* B_mat = A2 + gram_buf_elems;

        // 1. Batched Nesterov momentum + Frobenius norm squared (reads device grad_scale if given)
        UDIT_CUDA_CHECK(cudaMemsetAsync(norm_sq_arr, 0, static_cast<size_t>(G) * sizeof(float),
                                        ctx.stream));
        size_t n_vec = (slice_elems + 7ULL) >> 3;
        int blk_red = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 256ULL));
        if (blk_red < 1) blk_red = 1;
        dim3 grid_mom(static_cast<unsigned>(blk_red), static_cast<unsigned>(G));
        muon_batched_momentum_nesterov_kernel<<<grid_mom, 256, 0, ctx.stream>>>(
            d_slices, u_buf, slice_elems, momentum, grad_scale_val, d_grad_scale, norm_sq_arr);

        // 2. Batched normalize (+ high-occupancy tiled 32x32 transpose when rows > cols)
        if (transpose) {
            dim3 grid_tr(static_cast<unsigned>((cols + 31) / 32),
                         static_cast<unsigned>((rows + 31) / 32), static_cast<unsigned>(G));
            dim3 blk_tr(32, 8);
            muon_batched_normalize_transpose_tiled_kernel<<<grid_tr, blk_tr, 0, ctx.stream>>>(
                u_buf, x_cur, rows, cols, norm_sq_arr);
        } else {
            int blk_cp = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
            if (blk_cp < 1) blk_cp = 1;
            dim3 grid_cp(static_cast<unsigned>(blk_cp), static_cast<unsigned>(G));
            muon_batched_normalize_copy_kernel<<<grid_cp, 256, 0, ctx.stream>>>(
                u_buf, x_cur, slice_elems, norm_sq_arr);
        }

        // 3. Newton-Schulz-5 iterations:
        //    - Iterations 0..ns_steps-2 use Blackwell sm_120 MXFP8 Tensor Cores for >=512x512
        //    - Final iteration (and smaller shapes) runs strided-batched BF16 (zero memcpy)
        size_t total_gram = static_cast<size_t>(G) * gram_elems;
        size_t gram_vec = (total_gram + 7ULL) >> 3;
        int blk_gram = static_cast<int>(std::min<size_t>(ceil_div(gram_vec, 256ULL), 65535ULL));
        if (blk_gram < 1) blk_gram = 1;

        for (int it = 0; it < ns_steps; ++it) {
            bool iter_mxfp8 = use_mxfp8 && (it < ns_steps - 1);
            bool mxfp8_ok = false;

            if (iter_mxfp8) {
                mxfp8_ok = true;
                for (int s = 0; s < G; ++s) {
                    bf16* xs = x_cur + static_cast<size_t>(s) * slice_elems;
                    bf16* as = A + static_cast<size_t>(s) * gram_elems;
                    bf16* a2s = A2 + static_cast<size_t>(s) * gram_elems;
                    if (!gemm_mxfp8_tn_raw(ctx, xs, xs, nullptr, as, r_ns, r_ns, c_ns, 0.0f) ||
                        !gemm_mxfp8_tn_raw(ctx, as, as, nullptr, a2s, r_ns, r_ns, r_ns, 0.0f)) {
                        mxfp8_ok = false;
                        break;
                    }
                }
                if (mxfp8_ok) {
                    muon_lincomb_bf16_kernel<<<blk_gram, 256, 0, ctx.stream>>>(A, A2, B_mat, kB,
                                                                               kC, total_gram);
                    for (int s = 0; s < G; ++s) {
                        bf16* xs = x_cur + static_cast<size_t>(s) * slice_elems;
                        bf16* xns = x_next + static_cast<size_t>(s) * slice_elems;
                        bf16* bs = B_mat + static_cast<size_t>(s) * gram_elems;
                        if (!gemm_mxfp8_sym_left_raw(ctx, bs, xs, xns, r_ns, c_ns, kA)) {
                            mxfp8_ok = false;
                            break;
                        }
                    }
                }
            }

            if (!mxfp8_ok) {
                // Strided-batched BF16: A = X*X^T (TN), A2 = A*A^T (TN via symmetry),
                // X_next = 1.0*B*X + kA*X (C != D, zero cudaMemcpyAsync!)
                gemm_bf16_strided_batched(ctx, false, true, r_ns, r_ns, c_ns, 1.0f, x_cur, c_ns,
                                          static_cast<long long>(slice_elems), x_cur, c_ns,
                                          static_cast<long long>(slice_elems), 0.0f, nullptr, r_ns,
                                          static_cast<long long>(gram_elems), A, r_ns,
                                          static_cast<long long>(gram_elems), G);
                gemm_bf16_strided_batched(ctx, false, true, r_ns, r_ns, r_ns, 1.0f, A, r_ns,
                                          static_cast<long long>(gram_elems), A, r_ns,
                                          static_cast<long long>(gram_elems), 0.0f, nullptr, r_ns,
                                          static_cast<long long>(gram_elems), A2, r_ns,
                                          static_cast<long long>(gram_elems), G);
                muon_lincomb_bf16_kernel<<<blk_gram, 256, 0, ctx.stream>>>(A, A2, B_mat, kB, kC,
                                                                           total_gram);
                gemm_bf16_strided_batched(ctx, false, false, r_ns, c_ns, r_ns, 1.0f, B_mat, r_ns,
                                          static_cast<long long>(gram_elems), x_cur, c_ns,
                                          static_cast<long long>(slice_elems), kA, x_cur, c_ns,
                                          static_cast<long long>(slice_elems), x_next, c_ns,
                                          static_cast<long long>(slice_elems), G);
            }
            std::swap(x_cur, x_next);
        }

        // 4. Batched apply update (+ high-occupancy tiled 32x32 un-transpose when rows > cols)
        if (transpose) {
            dim3 grid_tr(static_cast<unsigned>((cols + 31) / 32),
                         static_cast<unsigned>((rows + 31) / 32), static_cast<unsigned>(G));
            dim3 blk_tr(32, 8);
            muon_batched_apply_transpose_tiled_kernel<<<grid_tr, blk_tr, 0, ctx.stream>>>(
                d_slices, x_cur, rows, cols, lr, aspect_scale);
        } else {
            int blk_cp = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
            if (blk_cp < 1) blk_cp = 1;
            dim3 grid_cp(static_cast<unsigned>(blk_cp), static_cast<unsigned>(G));
            muon_batched_apply_copy_kernel<<<grid_cp, 256, 0, ctx.stream>>>(
                d_slices, x_cur, slice_elems, lr, aspect_scale);
        }
        UDIT_CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void sample_shifted_logit_normal_t(CudaContext& ctx, float* t_out, int B, float alpha) {
    if (B <= 0) return;
    int blocks = static_cast<int>(ceil_div(static_cast<size_t>(B), 256ULL));
    // curandGenerateNormal requires an even element count
    if ((B & 1) == 0) {
        UDIT_CURAND_CHECK(
            curandGenerateNormal(ctx.curand_gen, t_out, static_cast<size_t>(B), 0.0f, 1.0f));
        shifted_logit_normal_kernel<<<blocks, 256, 0, ctx.stream>>>(t_out, t_out, B, alpha);
    } else {
        size_t gen_n = static_cast<size_t>(B + 1);
        float* tmp = ctx.ensure_norm_bwd_scratch(gen_n);
        UDIT_CURAND_CHECK(curandGenerateNormal(ctx.curand_gen, tmp, gen_n, 0.0f, 1.0f));
        shifted_logit_normal_kernel<<<blocks, 256, 0, ctx.stream>>>(tmp, t_out, B, alpha);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void rect_flow_interpolate(CudaContext& ctx, const bf16* x0, const bf16* eps, const float* t,
                           bf16* x_t, bf16* v_target, int B, size_t elems_per_sample) {
    if (B <= 0 || elems_per_sample == 0) return;
    size_t n_vec = (elems_per_sample + 7ULL) >> 3;
    int blk_x = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
    if (blk_x < 1) blk_x = 1;
    int blk_y = std::min(B, 65535);
    dim3 grid(static_cast<unsigned>(blk_x), static_cast<unsigned>(blk_y));
    rect_flow_interpolate_kernel<<<grid, 256, 0, ctx.stream>>>(x0, eps, t, x_t, v_target, B,
                                                               elems_per_sample);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void mse_loss_fwd_bwd_async(CudaContext& ctx, const bf16* pred, const bf16* target, bf16* dpred,
                            size_t n, float weight, bool accumulate_grad, float* d_loss_out) {
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_loss_out, 0, sizeof(float), ctx.stream));
    if (n == 0) return;
    size_t n_vec = (n + 7ULL) >> 3;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 1024ULL));
    if (blocks < 1) blocks = 1;
    if (dpred == nullptr) {
        mse_loss_fwd_bwd_kernel<false, false>
            <<<blocks, 256, 0, ctx.stream>>>(pred, target, nullptr, n, weight, d_loss_out);
    } else if (accumulate_grad) {
        mse_loss_fwd_bwd_kernel<true, true>
            <<<blocks, 256, 0, ctx.stream>>>(pred, target, dpred, n, weight, d_loss_out);
    } else {
        mse_loss_fwd_bwd_kernel<true, false>
            <<<blocks, 256, 0, ctx.stream>>>(pred, target, dpred, n, weight, d_loss_out);
    }
    UDIT_CUDA_CHECK(cudaGetLastError());
}

float mse_loss_fwd_bwd(CudaContext& ctx, const bf16* pred, const bf16* target, bf16* dpred,
                       size_t n, float weight, bool accumulate_grad) {
    if (n == 0) return 0.0f;
    float* d_loss = ctx.loss_slot_ptr(0);
    mse_loss_fwd_bwd_async(ctx, pred, target, dpred, n, weight, accumulate_grad, d_loss);
    UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx.h_pinned_scalars[0], d_loss, sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream));
    ctx.sync();
    return ctx.h_pinned_scalars[0];
}

void cosine_repa_loss_fwd_bwd_async(CudaContext& ctx, const bf16* pred, const bf16* target,
                                    bf16* dpred, int num_tokens, int D, float weight,
                                    float* d_loss_out) {
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_loss_out, 0, sizeof(float), ctx.stream));
    if (num_tokens <= 0 || D <= 0) return;
    cosine_token_loss_fwd_bwd_kernel<<<num_tokens, 256, 0, ctx.stream>>>(
        pred, target, dpred, num_tokens, D, weight, 1.0f, d_loss_out);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

float cosine_repa_loss_fwd_bwd(CudaContext& ctx, const bf16* pred, const bf16* target, bf16* dpred,
                               int num_tokens, int D, float weight) {
    if (num_tokens <= 0 || D <= 0) return 0.0f;
    float* d_loss = ctx.loss_slot_ptr(0);
    cosine_repa_loss_fwd_bwd_async(ctx, pred, target, dpred, num_tokens, D, weight, d_loss);
    UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx.h_pinned_scalars[0], d_loss, sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream));
    ctx.sync();
    return ctx.h_pinned_scalars[0];
}

void feature_distill_loss_fwd_bwd_async(CudaContext& ctx, const bf16* pred, const bf16* target,
                                        bf16* dpred, int num_tokens, int D, float weight,
                                        float* d_loss_out) {
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_loss_out, 0, sizeof(float), ctx.stream));
    if (num_tokens <= 0 || D <= 0) return;
    cosine_token_loss_fwd_bwd_kernel<<<num_tokens, 256, 0, ctx.stream>>>(
        pred, target, dpred, num_tokens, D, weight, 3.0f, d_loss_out);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

float feature_distill_loss_fwd_bwd(CudaContext& ctx, const bf16* pred, const bf16* target,
                                   bf16* dpred, int num_tokens, int D, float weight) {
    if (num_tokens <= 0 || D <= 0) return 0.0f;
    float* d_loss = ctx.loss_slot_ptr(0);
    feature_distill_loss_fwd_bwd_async(ctx, pred, target, dpred, num_tokens, D, weight, d_loss);
    UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx.h_pinned_scalars[0], d_loss, sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream));
    ctx.sync();
    return ctx.h_pinned_scalars[0];
}

void dmd2_velocity_surrogate_bwd_async(CudaContext& ctx, const bf16* v_real_cfg, const bf16* v_fake,
                                       const float* t_dmd, bf16* dx0_hat, int B,
                                       size_t elems_per_sample, float weight, float* d_loss_out) {
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_loss_out, 0, sizeof(float), ctx.stream));
    if (B <= 0 || elems_per_sample == 0) return;
    size_t n_vec = (elems_per_sample + 7ULL) >> 3;
    int blk_y = std::min(B, 65535);
    size_t max_blk_x = std::max<size_t>(1ULL, 1024ULL / static_cast<size_t>(std::min(blk_y, 1024)));
    int blk_x = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), max_blk_x));
    if (blk_x < 1) blk_x = 1;
    dim3 grid(static_cast<unsigned>(blk_x), static_cast<unsigned>(blk_y));
    dmd2_velocity_surrogate_kernel<<<grid, 256, 0, ctx.stream>>>(
        v_real_cfg, v_fake, t_dmd, dx0_hat, B, elems_per_sample, weight, d_loss_out);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

float dmd2_velocity_surrogate_bwd(CudaContext& ctx, const bf16* v_real_cfg, const bf16* v_fake,
                                  const float* t_dmd, bf16* dx0_hat, int B, size_t elems_per_sample,
                                  float weight) {
    if (B <= 0 || elems_per_sample == 0) return 0.0f;
    float* d_loss = ctx.loss_slot_ptr(0);
    dmd2_velocity_surrogate_bwd_async(ctx, v_real_cfg, v_fake, t_dmd, dx0_hat, B, elems_per_sample,
                                      weight, d_loss);
    UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx.h_pinned_scalars[0], d_loss, sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream));
    ctx.sync();
    return ctx.h_pinned_scalars[0];
}

void euler_rf_step(CudaContext& ctx, bf16* x_t, const bf16* v_pred, float dt, size_t n) {
    if (n == 0) return;
    size_t n_vec = (n + 7ULL) >> 3;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
    if (blocks < 1) blocks = 1;
    euler_rf_step_kernel<<<blocks, 256, 0, ctx.stream>>>(x_t, v_pred, dt, n);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void cfg_combine_velocity(CudaContext& ctx, const bf16* v_uncond, const bf16* v_cond, bf16* v_out,
                          float cfg_scale, size_t n) {
    if (n == 0) return;
    size_t n_vec = (n + 7ULL) >> 3;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
    if (blocks < 1) blocks = 1;
    cfg_combine_kernel<<<blocks, 256, 0, ctx.stream>>>(v_uncond, v_cond, v_out, cfg_scale, n);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void compute_grad_clip_scale_cuda(CudaContext& ctx, const float* d_norm_sq, float max_norm,
                                  float inv_accum_scale, float* d_grad_scale_out) {
    compute_grad_clip_scale_kernel<<<1, 1, 0, ctx.stream>>>(d_norm_sq, max_norm, inv_accum_scale,
                                                            d_grad_scale_out);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void zero_tensors_multi_cuda(CudaContext& ctx, const TensorSpan* d_spans, int num_spans) {
    if (num_spans <= 0) return;
    zero_tensors_multi_kernel<<<kMultiTensorBlocks, 256, 0, ctx.stream>>>(d_spans, num_spans);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void accumulate_grad_norm_sq_cuda(CudaContext& ctx, const bf16* grad, size_t n,
                                  float* d_norm_sq_accum) {
    if (n == 0) return;
    size_t n_vec = (n + 7ULL) >> 3;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 512ULL));
    if (blocks < 1) blocks = 1;
    grad_norm_sq_kernel<<<blocks, 256, 0, ctx.stream>>>(grad, n, d_norm_sq_accum);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void accumulate_grad_norm_sq_multi_dev_cuda(CudaContext& ctx, const TensorSpan* d_spans,
                                            int num_spans, float* d_norm_sq_accum) {
    if (num_spans <= 0) return;
    grad_norm_sq_multi_kernel<<<kMultiTensorBlocks, 256, 0, ctx.stream>>>(d_spans, num_spans,
                                                                          d_norm_sq_accum);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void accumulate_grad_norm_sq_multi_cuda(CudaContext& ctx, const TensorSpan* host_spans,
                                        int num_spans, float* d_norm_sq_accum) {
    if (num_spans <= 0) return;
    size_t bytes = static_cast<size_t>(num_spans) * sizeof(TensorSpan);
    auto* d_spans = reinterpret_cast<TensorSpan*>(ctx.ensure_multitensor_scratch(bytes));
    UDIT_CUDA_CHECK(cudaMemcpyAsync(d_spans, host_spans, bytes, cudaMemcpyHostToDevice, ctx.stream));
    accumulate_grad_norm_sq_multi_dev_cuda(ctx, d_spans, num_spans, d_norm_sq_accum);
}

float compute_grad_norm_sq_cuda(CudaContext& ctx, const bf16* grad, size_t n) {
    if (n == 0) return 0.0f;
    float* d_sum = ctx.grad_norm_sq_ptr();
    UDIT_CUDA_CHECK(cudaMemsetAsync(d_sum, 0, sizeof(float), ctx.stream));
    accumulate_grad_norm_sq_cuda(ctx, grad, n, d_sum);
    UDIT_CUDA_CHECK(cudaMemcpyAsync(&ctx.h_pinned_scalars[0], d_sum, sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream));
    ctx.sync();
    return ctx.h_pinned_scalars[0];
}

void adamw_step_cuda(CudaContext& ctx, bf16* param_bf16, float* master_f32, const bf16* grad_bf16,
                     float* m_f32, float* v_f32, size_t n, float lr, float beta1, float beta2,
                     float wd, float eps, int step, float grad_scale) {
    if (n == 0) return;
    int s = std::max(1, step);
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, static_cast<float>(s)));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, static_cast<float>(s)));
    float step_size = lr * inv_bc1;
    float decay_mul = 1.0f - lr * wd;
    size_t n_vec = (n + 3ULL) >> 2;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
    if (blocks < 1) blocks = 1;
    adamw_step_kernel<<<blocks, 256, 0, ctx.stream>>>(
        param_bf16, master_f32, grad_bf16, m_f32, v_f32, n, beta1, 1.0f - beta1, beta2,
        1.0f - beta2, step_size, inv_bc2, decay_mul, eps, grad_scale);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void adamw_step_multi_cuda(CudaContext& ctx, const AdamWParamDesc* d_descs, int num_descs,
                           float lr, float beta1, float beta2, float eps, int step,
                           const float* d_grad_scale) {
    if (num_descs <= 0) return;
    int s = std::max(1, step);
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, static_cast<float>(s)));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, static_cast<float>(s)));
    float step_size = lr * inv_bc1;
    adamw_step_multi_kernel<<<kMultiTensorBlocks, 256, 0, ctx.stream>>>(
        d_descs, num_descs, lr, beta1, 1.0f - beta1, beta2, 1.0f - beta2, step_size, inv_bc2, eps,
        d_grad_scale);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void muon_ns5_batched_group_cuda(CudaContext& ctx, const MuonSliceDesc* host_slices, int num_slices,
                                 int rows, int cols, float lr, float momentum, int ns_steps,
                                 float grad_scale) {
    muon_ns5_batched_group_impl(ctx, host_slices, nullptr, num_slices, rows, cols, lr, momentum,
                                ns_steps, grad_scale, nullptr);
}

void muon_ns5_batched_group_dev_cuda(CudaContext& ctx, const MuonSliceDesc* d_slices,
                                     int num_slices, int rows, int cols, float lr, float momentum,
                                     int ns_steps, const float* d_grad_scale) {
    muon_ns5_batched_group_impl(ctx, nullptr, d_slices, num_slices, rows, cols, lr, momentum,
                                ns_steps, 1.0f, d_grad_scale);
}

void muon_ns5_step_cuda(CudaContext& ctx, bf16* param_bf16, float* master_f32,
                        const bf16* grad_bf16, bf16* momentum_bf16, int num_slices, int rows,
                        int cols, float lr, float momentum, float wd, int ns_steps,
                        float grad_scale) {
    if (num_slices <= 0 || rows <= 0 || cols <= 0) return;
    size_t slice_elems = static_cast<size_t>(rows) * cols;
    std::vector<MuonSliceDesc> descs(static_cast<size_t>(num_slices));
    for (int s = 0; s < num_slices; ++s) {
        size_t off = static_cast<size_t>(s) * slice_elems;
        descs[s] = {param_bf16 + off, master_f32 + off, grad_bf16 + off, momentum_bf16 + off, wd};
    }
    muon_ns5_batched_group_cuda(ctx, descs.data(), num_slices, rows, cols, lr, momentum, ns_steps,
                                grad_scale);
}

void ema_update_cuda(CudaContext& ctx, bf16* ema_bf16, const bf16* param_bf16, size_t n,
                     float decay) {
    if (n == 0) return;
    size_t n_vec = (n + 7ULL) >> 3;
    int blocks = static_cast<int>(std::min<size_t>(ceil_div(n_vec, 256ULL), 65535ULL));
    if (blocks < 1) blocks = 1;
    ema_update_kernel<<<blocks, 256, 0, ctx.stream>>>(ema_bf16, param_bf16, n, decay);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void ema_update_multi_dev_cuda(CudaContext& ctx, const TensorSpan* d_spans, int num_spans,
                               float decay) {
    if (num_spans <= 0) return;
    ema_update_multi_kernel<<<kMultiTensorBlocks, 256, 0, ctx.stream>>>(d_spans, num_spans, decay);
    UDIT_CUDA_CHECK(cudaGetLastError());
}

void ema_update_multi_cuda(CudaContext& ctx, const TensorSpan* host_spans, int num_spans,
                           float decay) {
    if (num_spans <= 0) return;
    size_t bytes = static_cast<size_t>(num_spans) * sizeof(TensorSpan);
    auto* d_spans = reinterpret_cast<TensorSpan*>(ctx.ensure_multitensor_scratch(bytes));
    UDIT_CUDA_CHECK(cudaMemcpyAsync(d_spans, host_spans, bytes, cudaMemcpyHostToDevice, ctx.stream));
    ema_update_multi_dev_cuda(ctx, d_spans, num_spans, decay);
}

}  // namespace udit
