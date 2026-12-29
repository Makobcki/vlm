/**
 * @file udit_train_torch.cpp
 * @brief Zero-Python-overhead C++20 PyTorch TORCH_LIBRARY binding for Blackwell sm_120f
 *        training ops (`libudit_train_ops.so`): MXFP8 GEMMs (beta=0/1), native SMEM-tiled
 *        dwconv7x7 (fwd/bwd/accum), and 6 native CUDA SMEM-tiled MXFP8 quantizers.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/SymInt.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <tuple>

extern "C" {
int udit_train_ops_version();
int udit_train_mxfp8_gemm_bf16(const void* A_fp8, const void* sfA, const void* B_fp8,
                               const void* sfB, void* D_bf16, int M, int N, int K, float beta,
                               uintptr_t stream_ptr);
int udit_train_quant_mxfp8_row(const void* x_bf16, void* q_row, void* sf_row, int M, int M_pad_row,
                               int M_sf_pad, int K, uintptr_t stream_ptr);
int udit_train_quant_mxfp8_dual(const void* x_bf16, void* q_row, void* sf_row, void* q_t,
                                void* sf_col, int M, int M_pad_row, int M_pad, int K, int K_sf_pad,
                                uintptr_t stream_ptr);
int udit_train_bias_gelu_quant_mxfp8_row(const void* x_bf16, const void* b_bf16, void* q_row,
                                         void* sf_row, int M, int M_pad_row, int M_sf_pad, int K,
                                         uintptr_t stream_ptr);
int udit_train_gelu_bwd_quant_mxfp8_dual_and_gt(const void* dg_bf16, const void* x_bf16,
                                                const void* b_bf16, void* dz_q, void* dz_sf_row,
                                                void* dz_t, void* dz_sf_col, void* g_t,
                                                void* g_sf_col, void* db_out_f32, int M,
                                                int M_pad_row, int M_pad, int K, int K_sf_pad,
                                                uintptr_t stream_ptr);
int udit_train_swiglu_quant_mxfp8_row(const void* gu_bf16, void* q_row, void* sf_row, int M,
                                      int M_pad_row, int M_sf_pad, int D, uintptr_t stream_ptr);
int udit_train_swiglu_bwd_quant_mxfp8_dual_and_st(const void* ds_bf16, const void* gu_bf16,
                                                  void* dgu_q, void* dgu_sf_row, void* dgu_t,
                                                  void* dgu_sf_col, void* s_t, void* s_sf_col,
                                                  int M, int M_pad_row, int M_pad, int D,
                                                  uintptr_t stream_ptr);
int udit_train_dwconv7x7_nhwc_fwd(const void* x_bf16, const void* w_bf16, void* y_bf16, int B,
                                  int H, int W, int C, uintptr_t stream_ptr);
int udit_train_dwconv7x7_nhwc_bwd(const void* dy_bf16, const void* x_bf16, const void* w_bf16,
                                  void* dx_bf16, void* dw_bf16, const void* dx_add_opt_bf16, int B,
                                  int H, int W, int C, int accum_dw, uintptr_t stream_ptr);
}

namespace {

inline uintptr_t current_stream_ptr(const at::Tensor& t) {
    return reinterpret_cast<uintptr_t>(
        at::cuda::getCurrentCUDAStream(t.device().index()).stream());
}

inline at::Tensor ensure_bf16_contig(const at::Tensor& t) {
    if (t.scalar_type() == at::kBFloat16 && t.is_contiguous()) return t;
    return t.to(at::kBFloat16).contiguous();
}

inline int64_t pad_up_i64(int64_t x, int64_t align) { return ((x + align - 1) / align) * align; }

inline c10::SymInt pad_up_sym(const c10::SymInt& x, int64_t align) {
    return ((x + (align - 1)) / align) * align;
}

// ----------------------------------------------------------------------------
// 1. MXFP8 GEMMs (beta=0.0 and direct beta=0.0/1.0 gradient accumulation)
// ----------------------------------------------------------------------------
at::Tensor mxfp8_gemm_bf16_cuda(const at::Tensor& a_fp8, const at::Tensor& sf_a,
                                const at::Tensor& b_fp8, const at::Tensor& sf_b) {
    const int64_t m = a_fp8.size(0);
    const int64_t k = a_fp8.size(1);
    const int64_t n = b_fp8.size(0);
    if (m == 0 || n == 0 || k == 0) {
        return at::zeros({m, n}, a_fp8.options().dtype(at::kBFloat16));
    }
    const c10::cuda::CUDAGuard guard(a_fp8.device());
    at::Tensor ac = a_fp8.contiguous();
    at::Tensor bc = b_fp8.contiguous();
    at::Tensor sfa = sf_a.contiguous();
    at::Tensor sfb = sf_b.contiguous();
    at::Tensor out = at::empty({m, n}, ac.options().dtype(at::kBFloat16));
    int st = udit_train_mxfp8_gemm_bf16(ac.data_ptr(), sfa.data_ptr(), bc.data_ptr(),
                                        sfb.data_ptr(), out.data_ptr(), static_cast<int>(m),
                                        static_cast<int>(n), static_cast<int>(k), 0.0f,
                                        current_stream_ptr(ac));
    TORCH_CHECK(st == 0, "udit_train_mxfp8_gemm_bf16 failed with code=", st, " for M=", m,
                ", N=", n, ", K=", k);
    return out;
}

at::Tensor mxfp8_gemm_bf16_meta(const at::Tensor& a_fp8, const at::Tensor& /*sf_a*/,
                                const at::Tensor& b_fp8, const at::Tensor& /*sf_b*/) {
    return at::empty_symint({a_fp8.sym_size(0), b_fp8.sym_size(0)},
                            a_fp8.options().dtype(at::kBFloat16));
}

void mxfp8_gemm_accum_bf16_cuda(const at::Tensor& a_fp8, const at::Tensor& sf_a,
                                const at::Tensor& b_fp8, const at::Tensor& sf_b,
                                const at::Tensor& d_bf16, at::Tensor& beta_flag) {
    const int64_t m = a_fp8.size(0);
    const int64_t k = a_fp8.size(1);
    const int64_t n = b_fp8.size(0);
    if (m == 0 || n == 0 || k == 0) return;
    TORCH_CHECK(d_bf16.is_contiguous() && d_bf16.scalar_type() == at::kBFloat16,
                "mxfp8_gemm_accum_bf16 requires contiguous BF16 d_bf16");
    const c10::cuda::CUDAGuard guard(a_fp8.device());
    const float beta = (*beta_flag.const_data_ptr<int64_t>() != 0) ? 1.0f : 0.0f;
    at::Tensor ac = a_fp8.contiguous();
    at::Tensor bc = b_fp8.contiguous();
    at::Tensor sfa = sf_a.contiguous();
    at::Tensor sfb = sf_b.contiguous();
    int st = udit_train_mxfp8_gemm_bf16(ac.data_ptr(), sfa.data_ptr(), bc.data_ptr(),
                                        sfb.data_ptr(), d_bf16.data_ptr(), static_cast<int>(m),
                                        static_cast<int>(n), static_cast<int>(k), beta,
                                        current_stream_ptr(ac));
    TORCH_CHECK(st == 0, "udit_train_mxfp8_gemm_bf16(accum beta=", beta, ") failed with code=", st,
                " for M=", m, ", N=", n, ", K=", k);
}

void mxfp8_gemm_accum_bf16_meta(const at::Tensor& /*a_fp8*/, const at::Tensor& /*sf_a*/,
                                const at::Tensor& /*b_fp8*/, const at::Tensor& /*sf_b*/,
                                const at::Tensor& /*d_bf16*/, at::Tensor& /*beta_flag*/) {}

// ----------------------------------------------------------------------------
// 2. Native SMEM-tiled NHWC Depthwise 7x7 Conv2d
// ----------------------------------------------------------------------------
at::Tensor dwconv7x7_native_fwd_cuda(const at::Tensor& x_nhwc, const at::Tensor& weight) {
    const c10::cuda::CUDAGuard guard(x_nhwc.device());
    at::Tensor xc = ensure_bf16_contig(x_nhwc);
    at::Tensor wc = ensure_bf16_contig(weight);
    at::Tensor out = at::empty_like(xc);
    int st = udit_train_dwconv7x7_nhwc_fwd(
        xc.data_ptr(), wc.data_ptr(), out.data_ptr(), static_cast<int>(xc.size(0)),
        static_cast<int>(xc.size(1)), static_cast<int>(xc.size(2)), static_cast<int>(xc.size(3)),
        current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_dwconv7x7_nhwc_fwd failed with code=", st);
    return out;
}

at::Tensor dwconv7x7_native_fwd_meta(const at::Tensor& x_nhwc, const at::Tensor& /*weight*/) {
    return at::empty_symint(x_nhwc.sym_sizes(), x_nhwc.options());
}

std::tuple<at::Tensor, at::Tensor> dwconv7x7_native_bwd_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc, const at::Tensor& weight,
    const std::optional<at::Tensor>& dx_add, bool need_dx, bool need_dw) {
    const c10::cuda::CUDAGuard guard(x_nhwc.device());
    at::Tensor dyc = ensure_bf16_contig(dy_nhwc);
    at::Tensor xc = ensure_bf16_contig(x_nhwc);
    at::Tensor wc = ensure_bf16_contig(weight);
    at::Tensor addc;
    const void* add_ptr = nullptr;
    if (need_dx && dx_add.has_value()) {
        addc = ensure_bf16_contig(dx_add.value());
        add_ptr = addc.data_ptr();
    }
    at::Tensor dx = need_dx ? at::empty_like(xc) : at::empty({0}, xc.options());
    at::Tensor dw = need_dw ? at::empty_like(wc) : at::empty({0}, wc.options());
    int st = udit_train_dwconv7x7_nhwc_bwd(
        dyc.data_ptr(), xc.data_ptr(), wc.data_ptr(), need_dx ? dx.data_ptr() : nullptr,
        need_dw ? dw.data_ptr() : nullptr, add_ptr, static_cast<int>(xc.size(0)),
        static_cast<int>(xc.size(1)), static_cast<int>(xc.size(2)), static_cast<int>(xc.size(3)), 0,
        current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_dwconv7x7_nhwc_bwd failed with code=", st);
    return {dx, dw};
}

std::tuple<at::Tensor, at::Tensor> dwconv7x7_native_bwd_meta(
    const at::Tensor& /*dy_nhwc*/, const at::Tensor& x_nhwc, const at::Tensor& weight,
    const std::optional<at::Tensor>& /*dx_add*/, bool need_dx, bool need_dw) {
    at::Tensor dx = need_dx ? at::empty_symint(x_nhwc.sym_sizes(), x_nhwc.options())
                            : at::empty({0}, x_nhwc.options());
    at::Tensor dw = need_dw ? at::empty_symint(weight.sym_sizes(), weight.options())
                            : at::empty({0}, weight.options());
    return {dx, dw};
}

at::Tensor dwconv7x7_native_bwd_accum_cuda(const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc,
                                           const at::Tensor& weight,
                                           const std::optional<at::Tensor>& dx_add,
                                           const at::Tensor& dw_buf, at::Tensor& beta_flag,
                                           bool need_dx) {
    const c10::cuda::CUDAGuard guard(x_nhwc.device());
    at::Tensor dyc = ensure_bf16_contig(dy_nhwc);
    at::Tensor xc = ensure_bf16_contig(x_nhwc);
    at::Tensor wc = ensure_bf16_contig(weight);
    at::Tensor addc;
    const void* add_ptr = nullptr;
    if (need_dx && dx_add.has_value()) {
        addc = ensure_bf16_contig(dx_add.value());
        add_ptr = addc.data_ptr();
    }
    TORCH_CHECK(dw_buf.is_contiguous() && dw_buf.scalar_type() == at::kBFloat16,
                "dwconv7x7_native_bwd_accum requires contiguous BF16 dw_buf");
    at::Tensor dx = need_dx ? at::empty_like(xc) : at::empty({0}, xc.options());
    int accum_dw = (*beta_flag.const_data_ptr<int64_t>() != 0) ? 1 : 0;
    int st = udit_train_dwconv7x7_nhwc_bwd(
        dyc.data_ptr(), xc.data_ptr(), wc.data_ptr(), need_dx ? dx.data_ptr() : nullptr,
        dw_buf.data_ptr(), add_ptr, static_cast<int>(xc.size(0)), static_cast<int>(xc.size(1)),
        static_cast<int>(xc.size(2)), static_cast<int>(xc.size(3)), accum_dw,
        current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_dwconv7x7_nhwc_bwd(accum) failed with code=", st);
    return dx;
}

at::Tensor dwconv7x7_native_bwd_accum_meta(const at::Tensor& /*dy_nhwc*/, const at::Tensor& x_nhwc,
                                           const at::Tensor& /*weight*/,
                                           const std::optional<at::Tensor>& /*dx_add*/,
                                           const at::Tensor& /*dw_buf*/, at::Tensor& /*beta_flag*/,
                                           bool need_dx) {
    return need_dx ? at::empty_symint(x_nhwc.sym_sizes(), x_nhwc.options())
                   : at::empty({0}, x_nhwc.options());
}

// ----------------------------------------------------------------------------
// 3. Native CUDA SMEM-tiled MXFP8 Quantizers
// ----------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor> quant_mxfp8_row_native_cuda(const at::Tensor& x) {
    const c10::cuda::CUDAGuard guard(x.device());
    at::Tensor xc = ensure_bf16_contig(x);
    const int64_t m = xc.size(0);
    const int64_t k = xc.size(1);
    const int64_t m_pad_row = pad_up_i64(m, 16);
    const int64_t m_sf_pad = pad_up_i64(m_pad_row, 128);
    const int64_t kb_pad = pad_up_i64(k / 32, 4);
    auto fp8_opts = xc.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = xc.options().dtype(at::kByte);
    if (m == 0 || k == 0) {
        return {at::empty({m_pad_row, k}, fp8_opts), at::full({m_sf_pad * kb_pad}, 127, u8_opts)};
    }
    at::Tensor q_row = at::empty({m_pad_row, k}, fp8_opts);
    at::Tensor sf_row = at::empty({m_sf_pad * kb_pad}, u8_opts);
    int st = udit_train_quant_mxfp8_row(xc.data_ptr(), q_row.data_ptr(), sf_row.data_ptr(),
                                        static_cast<int>(m), static_cast<int>(m_pad_row),
                                        static_cast<int>(m_sf_pad), static_cast<int>(k),
                                        current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_quant_mxfp8_row failed with code=", st);
    return {q_row, sf_row};
}

std::tuple<at::Tensor, at::Tensor> quant_mxfp8_row_native_meta(const at::Tensor& x) {
    c10::SymInt m = x.sym_size(0);
    c10::SymInt k = x.sym_size(1);
    c10::SymInt m_pad_row = pad_up_sym(m, 16);
    c10::SymInt m_sf_pad = pad_up_sym(m_pad_row, 128);
    c10::SymInt kb_pad = pad_up_sym(k / 32, 4);
    return {at::empty_symint({m_pad_row, k}, x.options().dtype(at::kFloat8_e4m3fn)),
            at::empty_symint({m_sf_pad * kb_pad}, x.options().dtype(at::kByte))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> quant_mxfp8_dual_native_cuda(
    const at::Tensor& x) {
    const c10::cuda::CUDAGuard guard(x.device());
    at::Tensor xc = ensure_bf16_contig(x);
    const int64_t m = xc.size(0);
    const int64_t k = xc.size(1);
    const int64_t m_pad_row = pad_up_i64(m, 16);
    const int64_t m_pad = pad_up_i64(m_pad_row, 128);
    const int64_t k_sf_pad = pad_up_i64(k, 128);
    const int64_t kb_pad = pad_up_i64(k / 32, 4);
    const int64_t mb_pad = m_pad / 32;
    auto fp8_opts = xc.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = xc.options().dtype(at::kByte);
    if (m == 0 || k == 0) {
        return {at::empty({m_pad_row, k}, fp8_opts), at::full({m_pad * kb_pad}, 127, u8_opts),
                at::empty({k, m_pad}, fp8_opts), at::full({k_sf_pad * mb_pad}, 127, u8_opts)};
    }
    at::Tensor q_row = at::empty({m_pad_row, k}, fp8_opts);
    at::Tensor sf_row = at::empty({m_pad * kb_pad}, u8_opts);
    at::Tensor q_t = at::empty({k, m_pad}, fp8_opts);
    at::Tensor sf_col = at::empty({k_sf_pad * mb_pad}, u8_opts);
    int st = udit_train_quant_mxfp8_dual(
        xc.data_ptr(), q_row.data_ptr(), sf_row.data_ptr(), q_t.data_ptr(), sf_col.data_ptr(),
        static_cast<int>(m), static_cast<int>(m_pad_row), static_cast<int>(m_pad),
        static_cast<int>(k), static_cast<int>(k_sf_pad), current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_quant_mxfp8_dual failed with code=", st);
    return {q_row, sf_row, q_t, sf_col};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> quant_mxfp8_dual_native_meta(
    const at::Tensor& x) {
    c10::SymInt m = x.sym_size(0);
    c10::SymInt k = x.sym_size(1);
    c10::SymInt m_pad_row = pad_up_sym(m, 16);
    c10::SymInt m_pad = pad_up_sym(m_pad_row, 128);
    c10::SymInt k_sf_pad = pad_up_sym(k, 128);
    c10::SymInt kb_pad = pad_up_sym(k / 32, 4);
    c10::SymInt mb_pad = m_pad / 32;
    auto fp8_opts = x.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = x.options().dtype(at::kByte);
    return {at::empty_symint({m_pad_row, k}, fp8_opts),
            at::empty_symint({m_pad * kb_pad}, u8_opts), at::empty_symint({k, m_pad}, fp8_opts),
            at::empty_symint({k_sf_pad * mb_pad}, u8_opts)};
}

std::tuple<at::Tensor, at::Tensor> bias_gelu_quant_mxfp8_row_native_cuda(const at::Tensor& x,
                                                                         const at::Tensor& bias) {
    const c10::cuda::CUDAGuard guard(x.device());
    at::Tensor xc = ensure_bf16_contig(x);
    at::Tensor bc = ensure_bf16_contig(bias);
    const int64_t m = xc.size(0);
    const int64_t k = xc.size(1);
    const int64_t m_pad_row = pad_up_i64(m, 16);
    const int64_t m_sf_pad = pad_up_i64(m_pad_row, 128);
    const int64_t kb_pad = pad_up_i64(k / 32, 4);
    auto fp8_opts = xc.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = xc.options().dtype(at::kByte);
    if (m == 0 || k == 0) {
        return {at::empty({m_pad_row, k}, fp8_opts), at::full({m_sf_pad * kb_pad}, 127, u8_opts)};
    }
    at::Tensor q_row = at::empty({m_pad_row, k}, fp8_opts);
    at::Tensor sf_row = at::empty({m_sf_pad * kb_pad}, u8_opts);
    int st = udit_train_bias_gelu_quant_mxfp8_row(
        xc.data_ptr(), bc.data_ptr(), q_row.data_ptr(), sf_row.data_ptr(), static_cast<int>(m),
        static_cast<int>(m_pad_row), static_cast<int>(m_sf_pad), static_cast<int>(k),
        current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_bias_gelu_quant_mxfp8_row failed with code=", st);
    return {q_row, sf_row};
}

std::tuple<at::Tensor, at::Tensor> bias_gelu_quant_mxfp8_row_native_meta(
    const at::Tensor& x, const at::Tensor& /*bias*/) {
    return quant_mxfp8_row_native_meta(x);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gelu_bwd_quant_mxfp8_dual_and_gt_native_cuda(const at::Tensor& dg, const at::Tensor& x,
                                             const at::Tensor& bias) {
    const c10::cuda::CUDAGuard guard(x.device());
    at::Tensor dgc = ensure_bf16_contig(dg);
    at::Tensor xc = ensure_bf16_contig(x);
    at::Tensor bc = ensure_bf16_contig(bias);
    const int64_t m = xc.size(0);
    const int64_t k = xc.size(1);
    const int64_t m_pad_row = pad_up_i64(m, 16);
    const int64_t m_pad = pad_up_i64(m_pad_row, 128);
    const int64_t k_sf_pad = pad_up_i64(k, 128);
    const int64_t kb_pad = pad_up_i64(k / 32, 4);
    const int64_t mb_pad = m_pad / 32;
    auto fp8_opts = xc.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = xc.options().dtype(at::kByte);
    if (m == 0 || k == 0) {
        return {at::empty({m_pad_row, k}, fp8_opts),
                at::full({m_pad * kb_pad}, 127, u8_opts),
                at::empty({k, m_pad}, fp8_opts),
                at::full({k_sf_pad * mb_pad}, 127, u8_opts),
                at::empty({k, m_pad}, fp8_opts),
                at::full({k_sf_pad * mb_pad}, 127, u8_opts),
                at::zeros_like(bias)};
    }
    at::Tensor dz_q = at::empty({m_pad_row, k}, fp8_opts);
    at::Tensor dz_sf_row = at::empty({m_pad * kb_pad}, u8_opts);
    at::Tensor dz_t = at::empty({k, m_pad}, fp8_opts);
    at::Tensor dz_sf_col = at::empty({k_sf_pad * mb_pad}, u8_opts);
    at::Tensor g_t = at::empty({k, m_pad}, fp8_opts);
    at::Tensor g_sf_col = at::empty({k_sf_pad * mb_pad}, u8_opts);
    at::Tensor db_f32 = at::empty({k}, xc.options().dtype(at::kFloat));
    int st = udit_train_gelu_bwd_quant_mxfp8_dual_and_gt(
        dgc.data_ptr(), xc.data_ptr(), bc.data_ptr(), dz_q.data_ptr(), dz_sf_row.data_ptr(),
        dz_t.data_ptr(), dz_sf_col.data_ptr(), g_t.data_ptr(), g_sf_col.data_ptr(),
        db_f32.data_ptr(), static_cast<int>(m), static_cast<int>(m_pad_row),
        static_cast<int>(m_pad), static_cast<int>(k), static_cast<int>(k_sf_pad),
        current_stream_ptr(xc));
    TORCH_CHECK(st == 0, "udit_train_gelu_bwd_quant_mxfp8_dual_and_gt failed with code=", st);
    at::Tensor db = (bias.scalar_type() == at::kFloat) ? db_f32 : db_f32.to(bias.scalar_type());
    return {dz_q, dz_sf_row, dz_t, dz_sf_col, g_t, g_sf_col, db};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gelu_bwd_quant_mxfp8_dual_and_gt_native_meta(const at::Tensor& /*dg*/, const at::Tensor& x,
                                             const at::Tensor& bias) {
    c10::SymInt m = x.sym_size(0);
    c10::SymInt k = x.sym_size(1);
    c10::SymInt m_pad_row = pad_up_sym(m, 16);
    c10::SymInt m_pad = pad_up_sym(m_pad_row, 128);
    c10::SymInt k_sf_pad = pad_up_sym(k, 128);
    c10::SymInt kb_pad = pad_up_sym(k / 32, 4);
    c10::SymInt mb_pad = m_pad / 32;
    auto fp8_opts = x.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = x.options().dtype(at::kByte);
    return {at::empty_symint({m_pad_row, k}, fp8_opts),
            at::empty_symint({m_pad * kb_pad}, u8_opts),
            at::empty_symint({k, m_pad}, fp8_opts),
            at::empty_symint({k_sf_pad * mb_pad}, u8_opts),
            at::empty_symint({k, m_pad}, fp8_opts),
            at::empty_symint({k_sf_pad * mb_pad}, u8_opts),
            at::empty_symint(bias.sym_sizes(), bias.options())};
}

std::tuple<at::Tensor, at::Tensor> swiglu_quant_mxfp8_row_native_cuda(const at::Tensor& gate_up) {
    const c10::cuda::CUDAGuard guard(gate_up.device());
    at::Tensor guc = ensure_bf16_contig(gate_up);
    const int64_t m = guc.size(0);
    const int64_t d = guc.size(1) / 2;
    const int64_t m_pad_row = pad_up_i64(m, 16);
    const int64_t m_sf_pad = pad_up_i64(m_pad_row, 128);
    const int64_t db_pad = pad_up_i64(d / 32, 4);
    auto fp8_opts = guc.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = guc.options().dtype(at::kByte);
    if (m == 0 || d == 0) {
        return {at::empty({m_pad_row, d}, fp8_opts), at::full({m_sf_pad * db_pad}, 127, u8_opts)};
    }
    at::Tensor q_row = at::empty({m_pad_row, d}, fp8_opts);
    at::Tensor sf_row = at::empty({m_sf_pad * db_pad}, u8_opts);
    int st = udit_train_swiglu_quant_mxfp8_row(guc.data_ptr(), q_row.data_ptr(), sf_row.data_ptr(),
                                               static_cast<int>(m), static_cast<int>(m_pad_row),
                                               static_cast<int>(m_sf_pad), static_cast<int>(d),
                                               current_stream_ptr(guc));
    TORCH_CHECK(st == 0, "udit_train_swiglu_quant_mxfp8_row failed with code=", st);
    return {q_row, sf_row};
}

std::tuple<at::Tensor, at::Tensor> swiglu_quant_mxfp8_row_native_meta(const at::Tensor& gate_up) {
    c10::SymInt m = gate_up.sym_size(0);
    c10::SymInt d = gate_up.sym_size(1) / 2;
    c10::SymInt m_pad_row = pad_up_sym(m, 16);
    c10::SymInt m_sf_pad = pad_up_sym(m_pad_row, 128);
    c10::SymInt db_pad = pad_up_sym(d / 32, 4);
    return {at::empty_symint({m_pad_row, d}, gate_up.options().dtype(at::kFloat8_e4m3fn)),
            at::empty_symint({m_sf_pad * db_pad}, gate_up.options().dtype(at::kByte))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
swiglu_bwd_quant_mxfp8_dual_and_st_native_cuda(const at::Tensor& ds, const at::Tensor& gate_up) {
    const c10::cuda::CUDAGuard guard(ds.device());
    at::Tensor dsc = ensure_bf16_contig(ds);
    at::Tensor guc = ensure_bf16_contig(gate_up);
    const int64_t m = dsc.size(0);
    const int64_t d = dsc.size(1);
    const int64_t m_pad_row = pad_up_i64(m, 16);
    const int64_t m_pad = pad_up_i64(m_pad_row, 128);
    const int64_t kb_2d = (2 * d) / 32;
    const int64_t mb_pad = m_pad / 32;
    auto fp8_opts = guc.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = guc.options().dtype(at::kByte);
    if (m == 0 || d == 0) {
        return {at::empty({m_pad_row, 2 * d}, fp8_opts),
                at::full({m_pad * kb_2d}, 127, u8_opts),
                at::empty({2 * d, m_pad}, fp8_opts),
                at::full({2 * d * mb_pad}, 127, u8_opts),
                at::empty({d, m_pad}, fp8_opts),
                at::full({d * mb_pad}, 127, u8_opts)};
    }
    at::Tensor dgu_q = at::empty({m_pad_row, 2 * d}, fp8_opts);
    at::Tensor dgu_sf_row = at::empty({m_pad * kb_2d}, u8_opts);
    at::Tensor dgu_t = at::empty({2 * d, m_pad}, fp8_opts);
    at::Tensor dgu_sf_col = at::empty({2 * d * mb_pad}, u8_opts);
    at::Tensor s_t = at::empty({d, m_pad}, fp8_opts);
    at::Tensor s_sf_col = at::empty({d * mb_pad}, u8_opts);
    int st = udit_train_swiglu_bwd_quant_mxfp8_dual_and_st(
        dsc.data_ptr(), guc.data_ptr(), dgu_q.data_ptr(), dgu_sf_row.data_ptr(), dgu_t.data_ptr(),
        dgu_sf_col.data_ptr(), s_t.data_ptr(), s_sf_col.data_ptr(), static_cast<int>(m),
        static_cast<int>(m_pad_row), static_cast<int>(m_pad), static_cast<int>(d),
        current_stream_ptr(guc));
    TORCH_CHECK(st == 0, "udit_train_swiglu_bwd_quant_mxfp8_dual_and_st failed with code=", st);
    return {dgu_q, dgu_sf_row, dgu_t, dgu_sf_col, s_t, s_sf_col};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
swiglu_bwd_quant_mxfp8_dual_and_st_native_meta(const at::Tensor& ds, const at::Tensor& gate_up) {
    c10::SymInt m = ds.sym_size(0);
    c10::SymInt d = ds.sym_size(1);
    c10::SymInt m_pad_row = pad_up_sym(m, 16);
    c10::SymInt m_pad = pad_up_sym(m_pad_row, 128);
    c10::SymInt kb_2d = (d * 2) / 32;
    c10::SymInt mb_pad = m_pad / 32;
    auto fp8_opts = gate_up.options().dtype(at::kFloat8_e4m3fn);
    auto u8_opts = gate_up.options().dtype(at::kByte);
    return {at::empty_symint({m_pad_row, d * 2}, fp8_opts),
            at::empty_symint({m_pad * kb_2d}, u8_opts),
            at::empty_symint({d * 2, m_pad}, fp8_opts),
            at::empty_symint({d * 2 * mb_pad}, u8_opts),
            at::empty_symint({d, m_pad}, fp8_opts),
            at::empty_symint({d * mb_pad}, u8_opts)};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(udit, m) {
    m.def("mxfp8_gemm_bf16(Tensor a_fp8, Tensor sf_a, Tensor b_fp8, Tensor sf_b) -> Tensor");
    m.def(
        "mxfp8_gemm_accum_bf16(Tensor a_fp8, Tensor sf_a, Tensor b_fp8, Tensor sf_b, "
        "Tensor d_bf16, Tensor(a!) beta_flag) -> ()");
    m.def("dwconv7x7_native_fwd(Tensor x_nhwc, Tensor weight) -> Tensor");
    m.def(
        "dwconv7x7_native_bwd(Tensor dy_nhwc, Tensor x_nhwc, Tensor weight, Tensor? dx_add, "
        "bool need_dx, bool need_dw) -> (Tensor, Tensor)");
    m.def(
        "dwconv7x7_native_bwd_accum(Tensor dy_nhwc, Tensor x_nhwc, Tensor weight, Tensor? dx_add, "
        "Tensor dw_buf, Tensor(a!) beta_flag, bool need_dx) -> Tensor");
    m.def("quant_mxfp8_row_native(Tensor x) -> (Tensor, Tensor)");
    m.def("quant_mxfp8_dual_native(Tensor x) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("bias_gelu_quant_mxfp8_row_native(Tensor x, Tensor bias) -> (Tensor, Tensor)");
    m.def(
        "gelu_bwd_quant_mxfp8_dual_and_gt_native(Tensor dg, Tensor x, Tensor bias) -> "
        "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("swiglu_quant_mxfp8_row_native(Tensor gate_up) -> (Tensor, Tensor)");
    m.def(
        "swiglu_bwd_quant_mxfp8_dual_and_st_native(Tensor ds, Tensor gate_up) -> "
        "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(udit, CUDA, m) {
    m.impl("mxfp8_gemm_bf16", mxfp8_gemm_bf16_cuda);
    m.impl("mxfp8_gemm_accum_bf16", mxfp8_gemm_accum_bf16_cuda);
    m.impl("dwconv7x7_native_fwd", dwconv7x7_native_fwd_cuda);
    m.impl("dwconv7x7_native_bwd", dwconv7x7_native_bwd_cuda);
    m.impl("dwconv7x7_native_bwd_accum", dwconv7x7_native_bwd_accum_cuda);
    m.impl("quant_mxfp8_row_native", quant_mxfp8_row_native_cuda);
    m.impl("quant_mxfp8_dual_native", quant_mxfp8_dual_native_cuda);
    m.impl("bias_gelu_quant_mxfp8_row_native", bias_gelu_quant_mxfp8_row_native_cuda);
    m.impl("gelu_bwd_quant_mxfp8_dual_and_gt_native",
           gelu_bwd_quant_mxfp8_dual_and_gt_native_cuda);
    m.impl("swiglu_quant_mxfp8_row_native", swiglu_quant_mxfp8_row_native_cuda);
    m.impl("swiglu_bwd_quant_mxfp8_dual_and_st_native",
           swiglu_bwd_quant_mxfp8_dual_and_st_native_cuda);
}

TORCH_LIBRARY_IMPL(udit, Meta, m) {
    m.impl("mxfp8_gemm_bf16", mxfp8_gemm_bf16_meta);
    m.impl("mxfp8_gemm_accum_bf16", mxfp8_gemm_accum_bf16_meta);
    m.impl("dwconv7x7_native_fwd", dwconv7x7_native_fwd_meta);
    m.impl("dwconv7x7_native_bwd", dwconv7x7_native_bwd_meta);
    m.impl("dwconv7x7_native_bwd_accum", dwconv7x7_native_bwd_accum_meta);
    m.impl("quant_mxfp8_row_native", quant_mxfp8_row_native_meta);
    m.impl("quant_mxfp8_dual_native", quant_mxfp8_dual_native_meta);
    m.impl("bias_gelu_quant_mxfp8_row_native", bias_gelu_quant_mxfp8_row_native_meta);
    m.impl("gelu_bwd_quant_mxfp8_dual_and_gt_native",
           gelu_bwd_quant_mxfp8_dual_and_gt_native_meta);
    m.impl("swiglu_quant_mxfp8_row_native", swiglu_quant_mxfp8_row_native_meta);
    m.impl("swiglu_bwd_quant_mxfp8_dual_and_st_native",
           swiglu_bwd_quant_mxfp8_dual_and_st_native_meta);
}
