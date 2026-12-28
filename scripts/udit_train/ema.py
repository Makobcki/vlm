"""Dual CPU EMA (0.999 and 0.9997) with zero VRAM overhead and safe in-place GPU weight swap."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import os
import platform
import queue
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Embedded C99 kernel for fused single-pass BF16 Dual-EMA with unbiased 16-bit stochastic rounding.
# Processes both `fast` and `slow` shadows in one streaming pass (~10 B/elem vs ~102 B/elem in eager
# PyTorch), uses a 2x-unrolled 8-lane XorShift32 PRNG (low 16 bits -> fast, high 16 bits -> slow),
# deterministically splits large tensors (>= 256K elems) across 2 POSIX threads to saturate dual-
# channel RAM bandwidth without starving the main training thread, preserves non-finite values
# without bit wraparound, and runs completely outside the Python GIL via ctypes.
_BF16_SR_EMA_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if !defined(_WIN32)
#include <pthread.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float lerp_f32(float a, float b, float w) {
    return (w < 0.5f) ? (a + w * (b - a)) : (b - (1.0f - w) * (b - a));
}

static inline uint16_t f32_to_bf16_sr(float x, uint32_t r16) {
    uint32_t u = f32_to_u32(x);
    uint32_t is_nonfin = ((u & 0x7F800000u) == 0x7F800000u);
    uint32_t rounded = (u + r16) >> 16;
    uint32_t nonfin = (u >> 16) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u);
    return (uint16_t)(is_nonfin ? nonfin : rounded);
}

static inline uint32_t splitmix32_next(uint32_t *state) {
    uint32_t z = (*state += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

#if defined(__AVX2__)
static inline __m256 avx2_lerp_ps(__m256 a, __m256 b, __m256 w_or_omw, int ge_half) {
    __m256 diff = _mm256_sub_ps(b, a);
#if defined(__FMA__)
    return ge_half
        ? _mm256_fnmadd_ps(w_or_omw, diff, b)
        : _mm256_fmadd_ps(w_or_omw, diff, a);
#else
    __m256 prod = _mm256_mul_ps(w_or_omw, diff);
    return ge_half ? _mm256_sub_ps(b, prod) : _mm256_add_ps(a, prod);
#endif
}

static inline __m256i xorshift32_avx2(__m256i st) {
    st = _mm256_xor_si256(st, _mm256_slli_epi32(st, 13));
    st = _mm256_xor_si256(st, _mm256_srli_epi32(st, 17));
    st = _mm256_xor_si256(st, _mm256_slli_epi32(st, 5));
    return st;
}

static inline __m128i f32x8_to_bf16x8_sr_avx2(__m256 x, __m256i r16) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i mant_mask = _mm256_set1_epi32(0x007FFFFF);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qnan_bit = _mm256_set1_epi32(0x0040);

    __m256i u = _mm256_castps_si256(x);
    __m256i is_nonfin = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, r16), 16);

    __m256i u_hi = _mm256_srli_epi32(u, 16);
    __m256i is_mant_zero = _mm256_cmpeq_epi32(_mm256_and_si256(u, mant_mask), zero);
    __m256i nonfin = _mm256_or_si256(u_hi, _mm256_andnot_si256(is_mant_zero, qnan_bit));
    __m256i res32 = _mm256_blendv_epi8(rounded, nonfin, is_nonfin);

    __m128i lo = _mm256_castsi256_si128(res32);
    __m128i hi = _mm256_extracti128_si256(res32, 1);
    return _mm_packus_epi32(lo, hi);
}
#endif

static void dual_ema_bf16_sr_from_bf16_1t(
    uint16_t *restrict fast,
    uint16_t *restrict slow,
    const uint16_t *restrict src,
    size_t n,
    float w_fast,
    float w_slow,
    uint32_t *restrict rng8
) {
    size_t i = 0;
#if defined(__AVX2__)
    __m256i st0 = _mm256_or_si256(
        _mm256_loadu_si256((const __m256i *)rng8), _mm256_set1_epi32(1)
    );
    __m256i st1 = _mm256_or_si256(
        _mm256_xor_si256(st0, _mm256_set1_epi32((int)0x9E3779B9u)), _mm256_set1_epi32(1)
    );
    const __m256i low16_mask = _mm256_set1_epi32(0xFFFF);

    const int f_ge_half = (w_fast >= 0.5f);
    const int s_ge_half = (w_slow >= 0.5f);
    const __m256 wf_v = _mm256_set1_ps(f_ge_half ? (1.0f - w_fast) : w_fast);
    const __m256 ws_v = _mm256_set1_ps(s_ge_half ? (1.0f - w_slow) : w_slow);

    for (; i + 16 <= n; i += 16) {
        st0 = xorshift32_avx2(st0);
        st1 = xorshift32_avx2(st1);

        __m128i s0 = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i f0 = _mm_loadu_si128((const __m128i *)(fast + i));
        __m128i l0 = _mm_loadu_si128((const __m128i *)(slow + i));
        __m128i s1 = _mm_loadu_si128((const __m128i *)(src + i + 8));
        __m128i f1 = _mm_loadu_si128((const __m128i *)(fast + i + 8));
        __m128i l1 = _mm_loadu_si128((const __m128i *)(slow + i + 8));

        __m256 sv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s0), 16));
        __m256 fv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(f0), 16));
        __m256 lv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(l0), 16));
        __m256 sv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s1), 16));
        __m256 fv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(f1), 16));
        __m256 lv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(l1), 16));

        __m256 fn0 = avx2_lerp_ps(fv0, sv0, wf_v, f_ge_half);
        __m256 ln0 = avx2_lerp_ps(lv0, sv0, ws_v, s_ge_half);
        __m256 fn1 = avx2_lerp_ps(fv1, sv1, wf_v, f_ge_half);
        __m256 ln1 = avx2_lerp_ps(lv1, sv1, ws_v, s_ge_half);

        _mm_storeu_si128(
            (__m128i *)(fast + i), f32x8_to_bf16x8_sr_avx2(fn0, _mm256_and_si256(st0, low16_mask))
        );
        _mm_storeu_si128(
            (__m128i *)(slow + i), f32x8_to_bf16x8_sr_avx2(ln0, _mm256_srli_epi32(st0, 16))
        );
        _mm_storeu_si128(
            (__m128i *)(fast + i + 8),
            f32x8_to_bf16x8_sr_avx2(fn1, _mm256_and_si256(st1, low16_mask))
        );
        _mm_storeu_si128(
            (__m128i *)(slow + i + 8), f32x8_to_bf16x8_sr_avx2(ln1, _mm256_srli_epi32(st1, 16))
        );
    }
    for (; i + 8 <= n; i += 8) {
        st0 = xorshift32_avx2(st0);
        __m128i s0 = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i f0 = _mm_loadu_si128((const __m128i *)(fast + i));
        __m128i l0 = _mm_loadu_si128((const __m128i *)(slow + i));
        __m256 sv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s0), 16));
        __m256 fv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(f0), 16));
        __m256 lv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(l0), 16));
        __m256 fn0 = avx2_lerp_ps(fv0, sv0, wf_v, f_ge_half);
        __m256 ln0 = avx2_lerp_ps(lv0, sv0, ws_v, s_ge_half);
        _mm_storeu_si128(
            (__m128i *)(fast + i), f32x8_to_bf16x8_sr_avx2(fn0, _mm256_and_si256(st0, low16_mask))
        );
        _mm_storeu_si128(
            (__m128i *)(slow + i), f32x8_to_bf16x8_sr_avx2(ln0, _mm256_srli_epi32(st0, 16))
        );
    }
    _mm256_storeu_si256((__m256i *)rng8, st0);
#endif
    for (; i < n; ++i) {
        uint32_t r = splitmix32_next(&rng8[0]);
        float sv = bf16_to_f32(src[i]);
        float fv = lerp_f32(bf16_to_f32(fast[i]), sv, w_fast);
        float lv = lerp_f32(bf16_to_f32(slow[i]), sv, w_slow);
        fast[i] = f32_to_bf16_sr(fv, r & 0xFFFFu);
        slow[i] = f32_to_bf16_sr(lv, r >> 16);
    }
}

static void dual_ema_bf16_sr_from_f32_1t(
    uint16_t *restrict fast,
    uint16_t *restrict slow,
    const float *restrict src,
    size_t n,
    float w_fast,
    float w_slow,
    uint32_t *restrict rng8
) {
    size_t i = 0;
#if defined(__AVX2__)
    __m256i st0 = _mm256_or_si256(
        _mm256_loadu_si256((const __m256i *)rng8), _mm256_set1_epi32(1)
    );
    __m256i st1 = _mm256_or_si256(
        _mm256_xor_si256(st0, _mm256_set1_epi32((int)0x9E3779B9u)), _mm256_set1_epi32(1)
    );
    const __m256i low16_mask = _mm256_set1_epi32(0xFFFF);

    const int f_ge_half = (w_fast >= 0.5f);
    const int s_ge_half = (w_slow >= 0.5f);
    const __m256 wf_v = _mm256_set1_ps(f_ge_half ? (1.0f - w_fast) : w_fast);
    const __m256 ws_v = _mm256_set1_ps(s_ge_half ? (1.0f - w_slow) : w_slow);

    for (; i + 16 <= n; i += 16) {
        st0 = xorshift32_avx2(st0);
        st1 = xorshift32_avx2(st1);

        __m256 sv0 = _mm256_loadu_ps(src + i);
        __m128i f0 = _mm_loadu_si128((const __m128i *)(fast + i));
        __m128i l0 = _mm_loadu_si128((const __m128i *)(slow + i));
        __m256 sv1 = _mm256_loadu_ps(src + i + 8);
        __m128i f1 = _mm_loadu_si128((const __m128i *)(fast + i + 8));
        __m128i l1 = _mm_loadu_si128((const __m128i *)(slow + i + 8));

        __m256 fv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(f0), 16));
        __m256 lv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(l0), 16));
        __m256 fv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(f1), 16));
        __m256 lv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(l1), 16));

        __m256 fn0 = avx2_lerp_ps(fv0, sv0, wf_v, f_ge_half);
        __m256 ln0 = avx2_lerp_ps(lv0, sv0, ws_v, s_ge_half);
        __m256 fn1 = avx2_lerp_ps(fv1, sv1, wf_v, f_ge_half);
        __m256 ln1 = avx2_lerp_ps(lv1, sv1, ws_v, s_ge_half);

        _mm_storeu_si128(
            (__m128i *)(fast + i), f32x8_to_bf16x8_sr_avx2(fn0, _mm256_and_si256(st0, low16_mask))
        );
        _mm_storeu_si128(
            (__m128i *)(slow + i), f32x8_to_bf16x8_sr_avx2(ln0, _mm256_srli_epi32(st0, 16))
        );
        _mm_storeu_si128(
            (__m128i *)(fast + i + 8),
            f32x8_to_bf16x8_sr_avx2(fn1, _mm256_and_si256(st1, low16_mask))
        );
        _mm_storeu_si128(
            (__m128i *)(slow + i + 8), f32x8_to_bf16x8_sr_avx2(ln1, _mm256_srli_epi32(st1, 16))
        );
    }
    for (; i + 8 <= n; i += 8) {
        st0 = xorshift32_avx2(st0);
        __m256 sv0 = _mm256_loadu_ps(src + i);
        __m128i f0 = _mm_loadu_si128((const __m128i *)(fast + i));
        __m128i l0 = _mm_loadu_si128((const __m128i *)(slow + i));
        __m256 fv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(f0), 16));
        __m256 lv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(l0), 16));
        __m256 fn0 = avx2_lerp_ps(fv0, sv0, wf_v, f_ge_half);
        __m256 ln0 = avx2_lerp_ps(lv0, sv0, ws_v, s_ge_half);
        _mm_storeu_si128(
            (__m128i *)(fast + i), f32x8_to_bf16x8_sr_avx2(fn0, _mm256_and_si256(st0, low16_mask))
        );
        _mm_storeu_si128(
            (__m128i *)(slow + i), f32x8_to_bf16x8_sr_avx2(ln0, _mm256_srli_epi32(st0, 16))
        );
    }
    _mm256_storeu_si256((__m256i *)rng8, st0);
#endif
    for (; i < n; ++i) {
        uint32_t r = splitmix32_next(&rng8[0]);
        float sv = src[i];
        float fv = lerp_f32(bf16_to_f32(fast[i]), sv, w_fast);
        float lv = lerp_f32(bf16_to_f32(slow[i]), sv, w_slow);
        fast[i] = f32_to_bf16_sr(fv, r & 0xFFFFu);
        slow[i] = f32_to_bf16_sr(lv, r >> 16);
    }
}

#if !defined(_WIN32)
typedef struct {
    uint16_t *fast;
    uint16_t *slow;
    const void *src;
    size_t n;
    float w_fast;
    float w_slow;
    uint32_t rng[8];
    int is_f32;
} _ema_worker_arg_t;

static void *_ema_worker_entry(void *arg) {
    _ema_worker_arg_t *a = (_ema_worker_arg_t *)arg;
    if (a->is_f32) {
        dual_ema_bf16_sr_from_f32_1t(
            a->fast, a->slow, (const float *)a->src, a->n, a->w_fast, a->w_slow, a->rng
        );
    } else {
        dual_ema_bf16_sr_from_bf16_1t(
            a->fast, a->slow, (const uint16_t *)a->src, a->n, a->w_fast, a->w_slow, a->rng
        );
    }
    return NULL;
}
#endif

void dual_ema_bf16_sr_from_bf16(
    uint16_t *restrict fast,
    uint16_t *restrict slow,
    const uint16_t *restrict src,
    size_t n,
    float w_fast,
    float w_slow,
    uint32_t *restrict rng8
) {
#if !defined(_WIN32)
    if (n >= 262144u) {
        size_t half = (n / 2u) & ~(size_t)15u;
        _ema_worker_arg_t arg2;
        arg2.fast = fast + half;
        arg2.slow = slow + half;
        arg2.src = src + half;
        arg2.n = n - half;
        arg2.w_fast = w_fast;
        arg2.w_slow = w_slow;
        arg2.is_f32 = 0;
        for (int k = 0; k < 8; ++k) {
            arg2.rng[k] = rng8[k] ^ (0xA5A5A5A5u + (uint32_t)k * 2654435761u);
        }
        pthread_t th;
        if (pthread_create(&th, NULL, _ema_worker_entry, &arg2) == 0) {
            dual_ema_bf16_sr_from_bf16_1t(fast, slow, src, half, w_fast, w_slow, rng8);
            pthread_join(th, NULL);
            return;
        }
        dual_ema_bf16_sr_from_bf16_1t(fast, slow, src, half, w_fast, w_slow, rng8);
        dual_ema_bf16_sr_from_bf16_1t(
            fast + half, slow + half, src + half, n - half, w_fast, w_slow, arg2.rng
        );
        return;
    }
#endif
    dual_ema_bf16_sr_from_bf16_1t(fast, slow, src, n, w_fast, w_slow, rng8);
}

void dual_ema_bf16_sr_from_f32(
    uint16_t *restrict fast,
    uint16_t *restrict slow,
    const float *restrict src,
    size_t n,
    float w_fast,
    float w_slow,
    uint32_t *restrict rng8
) {
#if !defined(_WIN32)
    if (n >= 262144u) {
        size_t half = (n / 2u) & ~(size_t)15u;
        _ema_worker_arg_t arg2;
        arg2.fast = fast + half;
        arg2.slow = slow + half;
        arg2.src = src + half;
        arg2.n = n - half;
        arg2.w_fast = w_fast;
        arg2.w_slow = w_slow;
        arg2.is_f32 = 1;
        for (int k = 0; k < 8; ++k) {
            arg2.rng[k] = rng8[k] ^ (0xA5A5A5A5u + (uint32_t)k * 2654435761u);
        }
        pthread_t th;
        if (pthread_create(&th, NULL, _ema_worker_entry, &arg2) == 0) {
            dual_ema_bf16_sr_from_f32_1t(fast, slow, src, half, w_fast, w_slow, rng8);
            pthread_join(th, NULL);
            return;
        }
        dual_ema_bf16_sr_from_f32_1t(fast, slow, src, half, w_fast, w_slow, rng8);
        dual_ema_bf16_sr_from_f32_1t(
            fast + half, slow + half, src + half, n - half, w_fast, w_slow, arg2.rng
        );
        return;
    }
#endif
    dual_ema_bf16_sr_from_f32_1t(fast, slow, src, n, w_fast, w_slow, rng8);
}
"""

_NATIVE_LIB_LOCK = threading.Lock()
_NATIVE_LIB_LOADED = False
_NATIVE_LIB: ctypes.CDLL | None = None


def _get_native_bf16_ema_lib() -> ctypes.CDLL | None:
    """Compile (once, atomically cached) and load the fused AVX2 C kernel for BF16+SR EMA."""
    global _NATIVE_LIB_LOADED, _NATIVE_LIB
    if _NATIVE_LIB_LOADED:
        return _NATIVE_LIB
    with _NATIVE_LIB_LOCK:
        if _NATIVE_LIB_LOADED:
            return _NATIVE_LIB
        _NATIVE_LIB = _compile_and_load_native_bf16_ema_lib()
        _NATIVE_LIB_LOADED = True
        return _NATIVE_LIB


def _detect_cpu_isa_variants() -> list[tuple[str, list[str]]]:
    """Return ordered `(isa_tag, compiler_flags)` candidates safe for the current CPU."""
    arch = platform.machine().lower()
    variants: list[tuple[str, list[str]]] = []
    if arch in ("x86_64", "amd64"):
        flags: set[str] = set()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("flags"):
                        _, _, rhs = line.partition(":")
                        flags.update(rhs.split())
                        break
            except OSError:
                pass
        if "avx2" in flags and "fma" in flags:
            variants.append(("avx2_fma", ["-std=c99", "-O3", "-mavx2", "-mfma"]))
        if "avx2" in flags:
            variants.append(("avx2", ["-std=c99", "-O3", "-mavx2"]))
    variants.append(("scalar", ["-std=c99", "-O3"]))
    return variants


def _resolve_c_compilers() -> list[list[str]]:
    """Return ordered candidate compiler argvs, skipping failing wrappers (e.g. sccache)."""
    candidates: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def _add(argv: list[str]) -> None:
        key = tuple(argv)
        if key not in seen:
            seen.add(key)
            candidates.append(argv)

    cc_env = os.environ.get("CC", "").strip()
    if cc_env:
        try:
            parts = shlex.split(cc_env)
        except ValueError:
            parts = []
        if parts and shutil.which(parts[0]):
            _add(parts)
    for name in ("gcc", "clang", "cc"):
        found = shutil.which(name)
        if found:
            _add([found])
    for direct in ("/usr/bin/gcc", "/usr/bin/clang", "/usr/bin/cc"):
        if os.path.isfile(direct) and os.access(direct, os.X_OK):
            _add([direct])
    return candidates


def _resolve_c_compiler() -> list[str] | None:
    """Return preferred compiler argv from `CC` (via `shlex.split`) or standard PATH compilers."""
    compilers = _resolve_c_compilers()
    return compilers[0] if compilers else None


def _ensure_safe_cache_dir(cache_dir: Path, *, require_private: bool) -> bool:
    """Create `cache_dir` and reject symlinked or non-owner-writable temp cache dirs."""
    try:
        if cache_dir.is_symlink():
            return False
        if not cache_dir.exists():
            cache_dir.mkdir(parents=True, mode=0o700 if require_private else 0o755, exist_ok=True)
        st = os.lstat(cache_dir)
        if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
            return False
        if require_private and hasattr(os, "getuid"):
            if st.st_uid != os.getuid():
                return False
            if (st.st_mode & 0o077) != 0:
                os.chmod(cache_dir, 0o700)
                st = os.lstat(cache_dir)
                if (st.st_mode & 0o077) != 0:
                    return False
        return True
    except OSError:
        return False


def _load_native_bf16_so(so_path: Path) -> ctypes.CDLL | None:
    try:
        lib = ctypes.CDLL(str(so_path))
        argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.dual_ema_bf16_sr_from_bf16.argtypes = argtypes
        lib.dual_ema_bf16_sr_from_bf16.restype = None
        lib.dual_ema_bf16_sr_from_f32.argtypes = argtypes
        lib.dual_ema_bf16_sr_from_f32.restype = None
        return lib
    except (OSError, AttributeError) as exc:
        logger.debug("Failed to load native BF16 SR EMA library %s: %s", so_path, exc)
        return None


def _compile_and_load_native_bf16_ema_lib() -> ctypes.CDLL | None:
    if sys.platform == "win32":
        return None
    compilers = _resolve_c_compilers()
    if not compilers:
        return None

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    uid_suffix = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
    cache_dirs: list[tuple[Path, bool]] = [
        (Path(__file__).resolve().parent / "__pycache__", False),
        (Path(tempfile.gettempdir()) / f"udit_ema_cache{uid_suffix}", True),
    ]
    variants = _detect_cpu_isa_variants()

    for cache_dir, require_private in cache_dirs:
        if not _ensure_safe_cache_dir(cache_dir, require_private=require_private):
            continue
        for cc_argv in compilers:
            for isa_tag, cflags in variants:
                key_src = (
                    f"{_BF16_SR_EMA_C_SOURCE}|{' '.join(cc_argv)}|{isa_tag}|"
                    f"{platform.machine()}|{sys.platform}"
                )
                key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
                cand = cache_dir / f"libudit_ema_bf16_sr_{isa_tag}_{key}{ext}"

                if cand.is_file() and not cand.is_symlink():
                    lib = _load_native_bf16_so(cand)
                    if lib is not None:
                        return lib
                    # Remove corrupt/incompatible cached binary and attempt fresh compile.
                    try:
                        cand.unlink(missing_ok=True)
                    except OSError:
                        pass

                tag = f"{os.getpid()}_{threading.get_ident()}"
                c_path = cache_dir / f".tmp_ema_sr_{tag}.c"
                tmp_so = cache_dir / f".tmp_ema_sr_{tag}{ext}"
                try:
                    c_path.write_text(_BF16_SR_EMA_C_SOURCE, encoding="utf-8")
                    cmd = [
                        *cc_argv,
                        *cflags,
                        "-pthread",
                        "-shared",
                        "-fPIC",
                        str(c_path),
                        "-o",
                        str(tmp_so),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0 or not tmp_so.is_file():
                        continue
                    os.replace(tmp_so, cand)
                    lib = _load_native_bf16_so(cand)
                    if lib is not None:
                        return lib
                    # Compiled OK but failed to load (e.g. `noexec` mount): try next cache dir.
                    break
                except OSError:
                    break
                finally:
                    c_path.unlink(missing_ok=True)
                    tmp_so.unlink(missing_ok=True)

    return None


def _make_initial_sr_lanes(seed: int = 0x5EED_E4A1) -> ctypes.Array[ctypes.c_uint32]:
    """Generate 8 deterministic well-mixed uint32 lane seeds via SplitMix64."""
    lanes = (ctypes.c_uint32 * 8)()
    x = seed & 0xFFFF_FFFF_FFFF_FFFF
    for idx in range(8):
        x = (x + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        z = z ^ (z >> 31)
        lanes[idx] = z & 0xFFFF_FFFF
    return lanes


@dataclass(slots=True)
class _EMAJob:
    params: list[tuple[str, torch.Tensor]]
    d_fast: float
    d_slow: float
    ready_event: Any | None
    device: torch.device


class DualCPUEMA:
    """Maintains two independent EMA weight shadow dicts strictly in system RAM (0 GB VRAM).

    Tracks all backbone parameters (excluding auxiliary training-only heads `repa_head.*`).
    Updates every `update_every` optimizer steps using `eff_decay = decay ** steps_since`.

    When `async_update=True`, updates run on a background daemon thread using tiny
    double-buffered staging slots sized to the largest single parameter (avoiding full-model
    pinned RAM allocation) and a single reusable FP32 scratch buffer.
    """

    def __init__(
        self,
        model: nn.Module,
        decays: tuple[float, float] = (0.999, 0.9997),
        update_every: int = 10,
        dtype: torch.dtype = torch.float32,
        use_warmup: bool = True,
        async_update: bool = False,
    ) -> None:
        self.fast_decay = float(decays[0])
        self.slow_decay = float(decays[1])
        self.update_every = max(1, int(update_every))
        self.dtype = dtype
        self.use_warmup = bool(use_warmup)
        self.async_update = bool(async_update)
        self.steps_since_update = 0

        self.fast: dict[str, torch.Tensor] = {}
        self.slow: dict[str, torch.Tensor] = {}
        self._max_numel = 0
        for name, p in self._iter_backbone_params(model):
            cpu_copy = p.detach().to(device="cpu", dtype=self.dtype, copy=True).contiguous()
            self.fast[name] = cpu_copy
            self.slow[name] = cpu_copy.clone()
            self._max_numel = max(self._max_numel, int(p.numel()))

        # Keep double-buffered pinned staging at ~32 MiB per BF16 slot (~64 MiB host RAM total)
        # to cut chunk-level `cudaEventSynchronize` barriers by ~2.5x while staying tiny on 16 GB.
        self._chunk_target_numel = max(self._max_numel, 16_777_216)
        self._scratch_fp32: torch.Tensor | None = None
        self._ema_work_fp32: torch.Tensor | None = None
        self._sr_rand_buf: torch.Tensor | None = None
        # Dedicated CPU generator/lane state so background EMA SR never mutates global RNG.
        self._sr_gen = torch.Generator(device="cpu").manual_seed(0x5EED_E4A1)
        self._sr_lanes = _make_initial_sr_lanes(0x5EED_E4A1)
        self._native_bf16_lib = _get_native_bf16_ema_lib() if self.dtype == torch.bfloat16 else None
        self._staging_slots: dict[torch.dtype, list[torch.Tensor]] = {}
        self._copy_stream: Any | None = None
        self._copy_stream_device: torch.device | None = None
        self._slot_events: list[Any] | None = None

        self._exc_lock = threading.Lock()
        self._worker_exc: BaseException | None = None
        self._copy_done = threading.Event()
        self._update_done = threading.Event()
        self._copy_done.set()
        self._update_done.set()

        self._job_queue: queue.Queue[_EMAJob | None] | None = None
        self._worker_thread: threading.Thread | None = None
        self._async_enabled = False
        if self.async_update:
            self._start_worker()

    def _start_worker(self) -> None:
        self._job_queue = queue.Queue()
        self._async_enabled = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="udit-cpu-ema"
        )
        self._worker_thread.start()

    @staticmethod
    def _iter_backbone_params(model: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
        raw_model = getattr(model, "_orig_mod", model)
        for name, p in raw_model.named_parameters():
            if name.startswith("repa_head."):
                continue
            yield name, p

    def _effective_decay(self, target_decay: float, step: int, delta_steps: int) -> float:
        d = target_decay
        if self.use_warmup:
            warmup_d = float(1 + step) / float(10 + step)
            d = min(d, warmup_d)
        return d ** float(max(1, delta_steps))

    def _raise_if_failed(self) -> None:
        with self._exc_lock:
            exc = self._worker_exc
            self._worker_exc = None
        if exc is not None:
            raise RuntimeError("Background DualCPUEMA update failed") from exc

    def _get_fp32_scratch(self, numel: int) -> torch.Tensor:
        if self._scratch_fp32 is None or int(self._scratch_fp32.numel()) < numel:
            alloc_n = max(numel, self._max_numel)
            self._scratch_fp32 = torch.empty(alloc_n, device="cpu", dtype=torch.float32)
        return self._scratch_fp32[:numel]

    def _get_bf16_sr_buffers(self, numel: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._ema_work_fp32 is None or int(self._ema_work_fp32.numel()) < numel:
            alloc_n = max(numel, self._max_numel)
            self._ema_work_fp32 = torch.empty(alloc_n, device="cpu", dtype=torch.float32)
        if self._sr_rand_buf is None or int(self._sr_rand_buf.numel()) < numel:
            alloc_n = max(numel, self._max_numel)
            self._sr_rand_buf = torch.empty(alloc_n, device="cpu", dtype=torch.int32)
        return self._ema_work_fp32[:numel], self._sr_rand_buf[:numel]

    def _lerp_bf16_sr_(
        self,
        dst: torch.Tensor,
        src_fp32: torch.Tensor,
        weight: float,
        work_fp32: torch.Tensor,
        rand_buf: torch.Tensor,
    ) -> None:
        """Update a BF16 EMA tensor in FP32 with unbiased 16-bit stochastic rounding."""
        work_view = work_fp32.view(dst.shape)
        work_view.copy_(dst)
        work_view.lerp_(src_fp32, weight)
        # Scalar sum check avoids allocating a full-size bool mask on the common all-finite path.
        if bool(torch.isfinite(work_view.sum()).item()):
            bits = work_view.view(torch.int32)
            torch.randint(
                0,
                65536,
                size=bits.shape,
                dtype=torch.int32,
                out=rand_buf.view(dst.shape),
                generator=self._sr_gen,
            )
            bits.add_(rand_buf.view(dst.shape))
            bits.bitwise_and_(-65536)
            dst.copy_(work_view)
            return

        bits = work_view.view(torch.int32)
        rand_view = rand_buf.view(dst.shape)
        torch.randint(
            0,
            65536,
            size=bits.shape,
            dtype=torch.int32,
            out=rand_view,
            generator=self._sr_gen,
        )
        rounded = ((bits + rand_view) & (-65536)).view(torch.float32)
        safe = torch.where(torch.isfinite(work_view), rounded, work_view)
        dst.copy_(safe)

    def _get_staging_slots(self, dtype: torch.dtype, numel: int, pin: bool) -> list[torch.Tensor]:
        slots = self._staging_slots.get(dtype)
        if slots is not None and int(slots[0].numel()) >= numel:
            return slots
        alloc_n = max(numel, self._chunk_target_numel)
        new_slots: list[torch.Tensor] = []
        for _ in range(2):
            buf: torch.Tensor | None = None
            if pin:
                try:
                    buf = torch.empty(alloc_n, device="cpu", dtype=dtype, pin_memory=True)
                except RuntimeError:
                    buf = None
            if buf is None:
                buf = torch.empty(alloc_n, device="cpu", dtype=dtype)
            new_slots.append(buf)
        self._staging_slots[dtype] = new_slots
        return new_slots

    def _ensure_cuda_copy_primitives(self, device: torch.device) -> tuple[Any, list[Any]]:
        if self._copy_stream is None or self._copy_stream_device != device:
            self._copy_stream = torch.cuda.Stream(device=device)
            self._copy_stream_device = device
            self._slot_events = [torch.cuda.Event(), torch.cuda.Event()]
        assert self._slot_events is not None
        return self._copy_stream, self._slot_events

    def _lerp_from_cpu_buf(
        self,
        name: str,
        src_cpu: torch.Tensor,
        w_fast: float,
        w_slow: float,
    ) -> None:
        numel = int(src_cpu.numel())
        if numel == 0:
            return

        if self.dtype == torch.bfloat16:
            fast_t = self.fast[name]
            slow_t = self.slow[name]
            lib = self._native_bf16_lib
            if (
                lib is not None
                and fast_t.device.type == "cpu"
                and slow_t.device.type == "cpu"
                and src_cpu.device.type == "cpu"
                and fast_t.dtype == torch.bfloat16
                and slow_t.dtype == torch.bfloat16
                and int(fast_t.numel()) == numel
                and int(slow_t.numel()) == numel
                and fast_t.is_contiguous()
                and slow_t.is_contiguous()
                and src_cpu.is_contiguous()
                and src_cpu.dtype in (torch.bfloat16, torch.float32)
            ):
                fn = (
                    lib.dual_ema_bf16_sr_from_bf16
                    if src_cpu.dtype == torch.bfloat16
                    else lib.dual_ema_bf16_sr_from_f32
                )
                fn(
                    fast_t.data_ptr(),
                    slow_t.data_ptr(),
                    src_cpu.data_ptr(),
                    numel,
                    w_fast,
                    w_slow,
                    ctypes.byref(self._sr_lanes),
                )
                return

            if src_cpu.dtype == torch.float32:
                src_f32 = src_cpu
            else:
                scratch = self._get_fp32_scratch(numel).view(src_cpu.shape)
                scratch.copy_(src_cpu)
                src_f32 = scratch
            # Small (1 - decay) steps (e.g. ~0.003 for decay=0.9997) stall under nearest BF16;
            # unbiased stochastic rounding preserves exact expected drift at half the RAM.
            work_fp32, rand_buf = self._get_bf16_sr_buffers(numel)
            self._lerp_bf16_sr_(fast_t, src_f32, w_fast, work_fp32, rand_buf)
            self._lerp_bf16_sr_(slow_t, src_f32, w_slow, work_fp32, rand_buf)
            return

        if src_cpu.dtype == self.dtype:
            src = src_cpu
        elif self.dtype == torch.float32:
            scratch = self._get_fp32_scratch(numel).view(src_cpu.shape)
            scratch.copy_(src_cpu)
            src = scratch
        else:
            src = src_cpu.to(dtype=self.dtype)
        self.fast[name].lerp_(src, w_fast)
        self.slow[name].lerp_(src, w_slow)

    def _run_update_job(self, job: _EMAJob) -> None:
        try:
            if not job.params:
                return
            w_fast = 1.0 - job.d_fast
            w_slow = 1.0 - job.d_slow

            if job.device.type == "cuda":
                with torch.cuda.device(job.device), torch.no_grad():
                    copy_stream, slot_events = self._ensure_cuda_copy_primitives(job.device)
                    if job.ready_event is not None:
                        copy_stream.wait_event(job.ready_event)

                    # Pack consecutive same-dtype parameters into ~16 MiB chunks so we issue
                    # ~50 chunk-level CUDA event synchronizations instead of ~486 per-tensor syncs.
                    chunks: list[tuple[torch.dtype, list[tuple[str, torch.Tensor, int]]]] = []
                    cur_dtype: torch.dtype | None = None
                    cur_items: list[tuple[str, torch.Tensor, int]] = []
                    cur_numel = 0
                    for name, p_det in job.params:
                        p_numel = int(p_det.numel())
                        if cur_items and (
                            p_det.dtype != cur_dtype
                            or cur_numel + p_numel > self._chunk_target_numel
                        ):
                            assert cur_dtype is not None
                            chunks.append((cur_dtype, cur_items))
                            cur_items = []
                            cur_numel = 0
                        cur_dtype = p_det.dtype
                        cur_items.append((name, p_det, p_numel))
                        cur_numel += p_numel
                    if cur_items:
                        assert cur_dtype is not None
                        chunks.append((cur_dtype, cur_items))

                    prev: tuple[list[tuple[str, torch.Tensor]], int] | None = None
                    for c_idx, (c_dtype, c_items) in enumerate(chunks):
                        slot = c_idx & 1
                        total_n = sum(n for _, _, n in c_items)
                        slots = self._get_staging_slots(c_dtype, total_n, pin=True)
                        slot_buf = slots[slot]
                        staged: list[tuple[str, torch.Tensor]] = []
                        offset = 0
                        with torch.cuda.stream(copy_stream):
                            for name, p_det, p_numel in c_items:
                                dst_view = slot_buf[offset : offset + p_numel].view(p_det.shape)
                                dst_view.copy_(p_det, non_blocking=True)
                                staged.append((name, dst_view))
                                offset += p_numel
                            slot_events[slot].record(copy_stream)

                        if prev is not None:
                            prev_staged, prev_slot = prev
                            slot_events[prev_slot].synchronize()
                            for prev_name, prev_view in prev_staged:
                                self._lerp_from_cpu_buf(prev_name, prev_view, w_fast, w_slow)
                        prev = (staged, slot)

                    if prev is not None:
                        prev_staged, prev_slot = prev
                        slot_events[prev_slot].synchronize()
                        self._copy_done.set()
                        for prev_name, prev_view in prev_staged:
                            self._lerp_from_cpu_buf(prev_name, prev_view, w_fast, w_slow)
                    else:
                        self._copy_done.set()
            else:
                with torch.no_grad():
                    for name, p_det in job.params:
                        self._lerp_from_cpu_buf(name, p_det, w_fast, w_slow)
                self._copy_done.set()
        except BaseException as exc:
            if self._copy_stream is not None:
                try:
                    self._copy_stream.synchronize()
                except Exception:
                    pass
            with self._exc_lock:
                self._worker_exc = exc
        finally:
            self._copy_done.set()
            self._update_done.set()

    def _worker_loop(self) -> None:
        assert self._job_queue is not None
        while True:
            job = self._job_queue.get()
            if job is None:
                return
            self._run_update_job(job)

    def _execute_sync_update(
        self,
        params: list[tuple[str, torch.Tensor]],
        d_fast: float,
        d_slow: float,
    ) -> None:
        w_fast = 1.0 - d_fast
        w_slow = 1.0 - d_slow
        with torch.no_grad():
            for name, p_det in params:
                if p_det.device.type == "cuda":
                    numel = int(p_det.numel())
                    slots = self._get_staging_slots(p_det.dtype, numel, pin=False)
                    cpu_view = slots[0][:numel].view(p_det.shape)
                    cpu_view.copy_(p_det)
                    self._lerp_from_cpu_buf(name, cpu_view, w_fast, w_slow)
                else:
                    self._lerp_from_cpu_buf(name, p_det, w_fast, w_slow)

    def wait_for_copy(self) -> None:
        """Wait until any active background DMA read of GPU weights has completed."""
        self._copy_done.wait()
        self._raise_if_failed()

    def wait(self) -> None:
        """Wait until any active background EMA update has fully completed."""
        self._update_done.wait()
        self._raise_if_failed()

    def close(self, timeout: float = 10.0) -> None:
        """Wait for any pending update, stop the worker thread, and release staging buffers."""
        thread = self._worker_thread
        if thread is not None:
            self._async_enabled = False
            try:
                self._update_done.wait(timeout=timeout)
            except Exception:
                pass
            if self._job_queue is not None:
                self._job_queue.put(None)
            if not sys.is_finalizing():
                try:
                    thread.join(timeout=timeout)
                except RuntimeError:
                    if not sys.is_finalizing():
                        raise
            if not thread.is_alive():
                if self._copy_stream is not None:
                    try:
                        self._copy_stream.synchronize()
                    except Exception:
                        pass
                self._worker_thread = None
                self._job_queue = None
                self._staging_slots.clear()
                self._scratch_fp32 = None
                self._ema_work_fp32 = None
                self._sr_rand_buf = None
                self._copy_stream = None
                self._copy_stream_device = None
                self._slot_events = None
            else:
                logger.warning("DualCPUEMA background worker did not exit within %.1fs.", timeout)
        else:
            self._staging_slots.clear()
            self._scratch_fp32 = None
            self._ema_work_fp32 = None
            self._sr_rand_buf = None
            self._copy_stream = None
            self._copy_stream_device = None
            self._slot_events = None
        self._raise_if_failed()

    @torch.no_grad()
    def maybe_update(self, model: nn.Module, step: int, force: bool = False) -> bool:
        """Update both CPU EMA dicts when `update_every` steps have elapsed (or `force=True`)."""
        self.steps_since_update += 1
        if not force and step != 1 and self.steps_since_update < self.update_every:
            return False

        self.wait()

        delta = self.steps_since_update
        self.steps_since_update = 0
        d_fast = self._effective_decay(self.fast_decay, step, delta)
        d_slow = self._effective_decay(self.slow_decay, step, delta)

        params = [(name, p.detach()) for name, p in self._iter_backbone_params(model)]
        if not params:
            return True

        if self._async_enabled and self._job_queue is not None:
            dev = params[0][1].device
            ready_event = None
            if dev.type == "cuda":
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(dev))
            self._copy_done.clear()
            self._update_done.clear()
            self._job_queue.put(
                _EMAJob(
                    params=params,
                    d_fast=d_fast,
                    d_slow=d_slow,
                    ready_event=ready_event,
                    device=dev,
                )
            )
            return True

        self._execute_sync_update(params, d_fast, d_slow)
        return True

    def _get_shadow(self, which: str) -> dict[str, torch.Tensor]:
        if which == "fast":
            return self.fast
        if which == "slow":
            return self.slow
        raise ValueError(f"Unknown EMA shadow {which!r}; expected 'fast' or 'slow'.")

    @contextlib.contextmanager
    def swap_to_model(self, model: nn.Module, which: str = "fast") -> Iterator[None]:
        """Temporarily replace GPU model weights with CPU EMA without duplicating VRAM."""
        from .fp8_linear import refresh_fp8_weights

        raw_model = getattr(model, "_orig_mod", model)
        self.wait()
        shadow = self._get_shadow(which)
        backup_cpu: dict[str, torch.Tensor] = {}
        try:
            with torch.inference_mode(False), torch.no_grad():
                for name, p in self._iter_backbone_params(raw_model):
                    backup_cpu[name] = p.detach().to(device="cpu", copy=True)
                    p.copy_(shadow[name].to(dtype=p.dtype, copy=False))
                refresh_fp8_weights(raw_model)
            yield
        finally:
            with torch.inference_mode(False), torch.no_grad():
                for name, p in self._iter_backbone_params(raw_model):
                    if name in backup_cpu:
                        p.copy_(backup_cpu[name])
                refresh_fp8_weights(raw_model)

    def copy_from_model(self, model: nn.Module) -> None:
        """Reset both EMA shadows to match current model weights (used for `--init-from`)."""
        self.wait()
        with torch.no_grad():
            for name, p in self._iter_backbone_params(model):
                cpu_copy = p.detach().to(device="cpu", dtype=self.dtype, copy=True)
                self.fast[name].copy_(cpu_copy)
                self.slow[name].copy_(cpu_copy)
        self.steps_since_update = 0

    def export_ema_state_dict(
        self,
        which: str = "fast",
        dtype: torch.dtype = torch.bfloat16,
        *,
        copy: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Export a compact inference-only backbone state dict from the selected CPU EMA.

        Pass `copy=False` only when the caller holds exclusive access while no background EMA
        update is scheduled (e.g., inside `save_training_checkpoint`) to avoid doubling RAM.
        """
        self.wait()
        shadow = self._get_shadow(which)
        if copy:
            return {k: v.to(dtype=dtype).cpu().clone() for k, v in shadow.items()}
        return {k: v.to(dtype=dtype, copy=False).cpu() for k, v in shadow.items()}

    def state_dict(self) -> dict[str, Any]:
        """Serialize both CPU EMA dicts and update metadata."""
        self.wait()
        return {
            "fast_decay": self.fast_decay,
            "slow_decay": self.slow_decay,
            "update_every": self.update_every,
            "steps_since_update": self.steps_since_update,
            "dtype": str(self.dtype),
            "fast": self.fast,
            "slow": self.slow,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore both CPU EMA dicts from a checkpoint."""
        self.wait()
        self.steps_since_update = int(state.get("steps_since_update", 0))
        fast_in = state.get("fast", {})
        slow_in = state.get("slow", {})
        for k in self.fast:
            if k in fast_in:
                self.fast[k].copy_(fast_in[k].to(device="cpu", dtype=self.dtype))
            if k in slow_in:
                self.slow[k].copy_(slow_in[k].to(device="cpu", dtype=self.dtype))
