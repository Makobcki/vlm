# Специфика NVIDIA Blackwell `sm_120` / `sm_120f` и CUDA 13.4

## 1. Аппаратные характеристики `sm_120` (Compute Capability 12.0)

Архитектура `sm_120` (семейство GB20x: GeForce RTX 50-серии, включая локальную RTX 5060 Ti и RTX 5090, а также рабочие станции RTX PRO Blackwell) существенно отличается от датацентрового Blackwell `sm_100` (B200/GB200). Все CUDA-ядра проекта спроектированы с учётом реальных ограничений `sm_120` по официальной документации CUDA 13.4 ([Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/13.4.0/blackwell-tuning-guide/index.html), [PTX ISA](https://docs.nvidia.com/cuda/archive/13.4.0/parallel-thread-execution/index.html)):

| Ресурс | `sm_120` (CC 12.0 — GeForce / RTX PRO) | `sm_100` (CC 10.0 — B200) |
|---|---|---|
| Макс. варпов / потоков на SM | **48 / 1 536** | 64 / 2 048 |
| 32-битные регистры на SM / поток | **65 536 (256 KB) / 255** | 65 536 / 255 |
| Tensor Memory (TMEM) на SM | **Отсутствует (0 KB)** | 256 KB |
| Объединённый L1 / Shared Memory на SM | **128 KB** | 256 KB (228 KB SMEM) |
| Макс. Shared Memory на CTA (блок) | **99 KB** (48 KB по умолчанию без opt-in) | 227 KB |
| Кластеры CTA и TMA Multicast | Только **`1×1×1`** (без multicast) | Мульти-CTA кластеры |
| Модель Tensor Core MMA | **Warp-синхронная `mma.sync.aligned`** | Асинхронная `tcgen05.mma` + TMEM |
| Single-CTA TMA (`cp.async.bulk`) | Поддерживается | Поддерживается |

Ключевое следствие для внимания: немодифицированные ядра **FlashAttention-3** (`sm_90a` `wgmma`) и **FlashAttention-4** (`sm_100a` `tcgen05` + TMEM) на `sm_120` не компилируются и не исполняются. Поэтому в src/kernels/flash_attn_sm120f.cu реализовано нативное тайловое ядро FlashAttention (`d_head = 64`, `Br = 64, Bc = 64`, 4 варпа) на базе warp-level Tensor Cores (`mma.sync.aligned` на `sm_120f`) с XOR-swizzled SMEM (0 конфликтов банков), 64-битной маской валидности через `__ballot_sync` и `ex2.approx.ftz.f32`:
* BF16 forward: **32 768 B SMEM** (3 CTA/SM), 164 регистра, 0 spills (~92% пика BF16 Tensor Cores на RTX 5060 Ti).
* FP8 forward (`E4M3` с прямой записью BF16 или MXFP8): **16 384 B SMEM** (4 CTA/SM), 119–121 регистр, 0 spills.
* Backward (`bwd_dq` / `bwd_dkv`): **18.5 / 19.0 KB SMEM**, 0 spills.

## 2. Семейный таргет компиляции `-arch=sm_120f`

Начиная с CUDA 12.9 / PTX 8.8 и в CUDA 13.4 (`nvcc` V13.4.92, PTX `.version 9.4`), суффикс **`f`** (`-arch=sm_120f`) задаёт компиляцию для семейства чипов `12.x` (`sm_120` GB20x, `sm_121` GB10 и совместимые решения `12.x`):

* В отличие от базового `-arch=sm_120`, флаг **`-arch=sm_120f`** открывает семейные инструкции Blackwell 5-го поколения для микромасштабируемых форматов: `.kind::f8f6f4`, `.kind::mxf8f6f4` (MXFP8/MXFP6/MXFP4 с `ue8m0`), `.kind::mxf4` и `.kind::mxf4nvf4` (NVFP4 с `ue4m3`).
* В отличие от жёсткого `-arch=sm_120a`, бинарники `sm_120f` сохраняют переносимость внутри всего семейства `12.x`.
* В device-коде выставляются макросы `__CUDA_ARCH__ == 1200` и `__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200`. Все вставки PTX `kind::mxf8f6f4` в src/kernels/gemm_sm120f.cu защищены условием `#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)`.
* В CMakeLists.txt автогенерация флагов CMake отключена (`set(CMAKE_CUDA_ARCHITECTURES OFF)`), чтобы `nvcc` получал ровно `-arch=sm_120f` без конфликтующих `-gencode`, при этом все цели компилируются со строгими `-Wall -Wextra` и **0 предупреждениями**.

## 3. Стратегия точности, автотюнинг cuBLASLt и фьюзинг ядер

В проекте реализованы три режима вычисления плотных матричных проекций (`PrecisionMode` в src/include/udit_config.h и src/kernels/gemm_sm120f.cu) с кэшируемым top-16 автотюнером эвристик cuBLASLt (защищённым от захвата CUDA Graph через `cudaStreamIsCapturing`):

1. **Базовый слой в BF16 / FP32 (всегда активен):**
   * Мастер-веса оптимизатора, статистики AdamW ($m, v$), редукции `RMSNorm`, расчёты `AdaLN-Single`, `3D-mRoPE`, онлайн-softmax `FlashAttention`, `Depthwise 7×7` (`dwconv7x7_nhwc_t8x16_c32_kernel`, 64 регистра, 25.4 KB SMEM, 3 CTA/SM), входной `Stem Conv3x3`, `Downsample Conv2x2` и финальный `Output Head Conv3x3` выполняются в BF16/FP32.
   * Это защищает динамический диапазон остаточных потоков, гейтов `AdaLN` и `U-Skip` и критично для устойчивости гибрида Muon + AdamW.
2. **`FP8_DYNAMIC` (`fp8`, рекомендуемый режим для обучения):**
   * На потребительском `sm_120` пропускная способность FP8 Tensor Cores с FP32-аккумуляцией вдвое выше BF16 с FP32-аккумуляцией, при вдвое меньшем трафике памяти.
   * Прямой проход квантует активации и веса в `E4M3` (`CUDA_R_8F_E4M3`, динамический `amax / 448`), обратный проход квантует градиенты `dY` в `E5M2` (`CUDA_R_8F_E5M2`, динамический `amax / 57344`) с расширенным диапазоном экспоненты и векторизованной упаковкой `__nv_cvt_float2_to_fp8x2(__NV_SATFINITE)`.
   * Для соблюдения требования cuBLASLt FP8 (`TN`-раскладка: `OP_T, OP_N`) при расчёте `dX` и `dW` применяется тайловое ядро `transpose_quantize_bf16_to_fp8_kernel` (`32×32` SMEM без конфликтов банков).
3. **`MXFP8_SM120F` (`mxfp8`, блочное масштабирование `VEC32_UE8M0`):**
   * Каждые 32 элемента вдоль оси `K` квантуются в `E4M3` с общим 8-битным экспоненциальным масштабом `UE8M0` ($2^{e-127}$), с защитой от `NaN`/`Inf` в `encode_ue8m0_from_amax`.
   * Для cuBLASLt (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`) факторы масштабирования упаковываются в официальный `128×4`-swizzled формат (`mxfp8_sf_swizzle_offset` в src/include/udit_common.cuh).
   * Межблочный фьюзинг в src/engine/udit_model.cu и src/kernels/norm_adaln_rope.cu (`gated_residual_uskip_rmsnorm_adaln[_mxfp8]_fwd`) объединяет финальный резидуал блока $s$, инъекцию U-Skip и `RMSNorm + AdaLN (+ MXFP8)` блока $s+1$ в один проход по HBM.
   * Дополнительно реализовано и протестировано на GPU автономное ядро `mxfp8_sm120f_ptx_gemm_f32` с прямой PTX-инструкцией `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`.

## 4. Измеренные характеристики на RTX 5060 Ti 8 GB (`sm_120f`)

* Инференс `./build/udit_infer --height 1024 --width 1024 --text-len 128 --nfe 4` (медиана 3 запусков):
  * `bf16`: **99.42 ms** (**24.86 ms/NFE**)
  * `fp8`: **47.99 ms** (**12.00 ms/NFE**)
  * `mxfp8`: **43.96 ms** (**10.99 ms/NFE**)
* В CUDA 13.0–13.4 устаревшие 32-байтовые векторные типы (`double4`, `longlong4` и др.) помечены как deprecated в пользу выровненных `*_32a`; в сборке задан `-D__NV_NO_VECTOR_DEPRECATION_DIAG`, а в ядрах используются стандартные `bf16`/`float`/`uint32_t`.
* При `grad_checkpoint_dit = true` блоки Core DiT сохраняют только входные тензоры `Z_in` и пересчитывают внутренние активации на обратном проходе. В сочетании с `--ema-cpu` (хранение EMA в хостовой памяти) полный `390.22M` `U-DiT-0.4B` в разрешении `1024×1024` (`L=256`) исполняет шаг обучения и 4-шаговый инференс прямо на локальной RTX 5060 Ti 8 GB.
