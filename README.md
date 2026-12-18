# `U-DiT-0.4B` (Single-Stream) — CUDA 13.4 (`sm_120f`) & Python

Реализация гибридной T2I-архитектуры **U-DiT-0.4B (Single-Stream)** (`ConvNeXt 64×64` + `Single-Stream DiT 32×32`, **390.22M** обучаемых параметров backbone, `0.58–0.65 TMAC/шаг` на `1024×1024`, целевой инференс 4 NFE DMD2 без CFG) на нативном стеке **CUDA 13.4 C++20** для **Blackwell (`sm_120f`)** с базовой точностью **BF16** и ускорением обучения в **FP8 / MXFP8**, плюс Python-скрипты (`uv`) для пре-кэша датасета, оркестрации стадий, валидации `TAEF2` и экспорта `.safetensors`.

## Структура репозитория

* CMakeLists.txt — сборка `libudit_sm120f.so`, `udit_train`, `udit_infer`, `test_udit_cuda` строго под `-arch=sm_120f` (CUDA 13.4, C++20).
* pyproject.toml — Python-окружение (`uv`, `numpy`, `safetensors`, `pytest`, `ruff`, опционально `[ml]`).
* src/include/ — заголовки контекста CUDA 13.4, конфигурации, реестра параметров, ядер, модели, тренера и C ABI (`udit_c_api.h`).
* src/kernels/ — CUDA-ядра `sm_120f`:
  * src/kernels/gemm_sm120f.cu — cuBLASLt `BF16`, динамический `FP8` (`E4M3`/`E5M2`, TN-транспонирование для backward), `MXFP8` (`VEC32_UE8M0` `128×4` swizzle) и нативное inline-PTX ядро `kind::mxf8f6f4` `m16n8k32`.
  * src/kernels/norm_adaln_rope.cu — `RMSNorm`, `AdaLN-Single`, гейтированные резидуалы, `U-Skip`, `QK-RMSNorm + 3D-mRoPE (16,24,24)` (NTK/YaRN, инвариантность к паддингу), `SwiGLU`, маскированный `AttnPool`.
  * src/kernels/flash_attn_sm120f.cu — нативный `sm_120f` FlashAttention (`d_head=64`, forward + backward, `< 48 KB` SMEM, строгая изоляция pad-токенов и `L_valid = 0`).
  * src/kernels/spatial_convnext.cu — `FLUX.2 vae.bn` 128-канальная субпиксельная нормализация, `PixelUnshuffle/Shuffle`, `Depthwise 7×7`, `3×3 im2col/col2im`, `2×2` fold/unfold.
  * src/kernels/optim_losses.cu — Logit-Normal со сдвигом $\alpha$, лоссы RF/REPA/Feature Distill/DMD2, гибридный оптимизатор `Muon (NS-5)` + `AdamW` и `EMA`.
* src/engine/ — полная модель `UDiTModel` (forward/backward, DiT gradient checkpointing, Looped-DiT v1.1), тренер стадий 1–4 `UDiTTrainer`, C ABI.
* src/cli/ — консольные бинарники `udit_train` и `udit_infer`.
* config/ — JSON-конфиги стадий 1–4 и R&D-абляции `Looped-DiT v1.1`.
* scripts/ — Python-мост (`udit_bridge.py`), пре-кэш `.uditshard` (`build_dataset_cache.py`), оркестратор (`train_pipeline.py`), инференс (`infer.py`), гейт `TAEF2` (`validate_taef2.py`) и конвертер `.safetensors` (`export_safetensors.py`).
* tests/ — C++/CUDA тестовый набор (`test_udit_cuda.cu`) и pytest-набор (`test_python_pipeline.py`).
* docs/ — подробная документация:
  * docs/architecture.md — топология сети, бюджет 390.22M, 3D-mRoPE, Looped-DiT v1.1 и 5 инвариантов.
  * docs/sm120f_cuda13_4.md — отличия Blackwell `sm_120` от `sm_100`, флаг `-arch=sm_120f` и точность BF16/FP8/MXFP8.
  * docs/training_and_distillation.md — пайплайн данных, стадии 1–4, Muon+AdamW и валидация `TAEF2`.

## Сборка и запуск

### 1. Сборка C++/CUDA (`sm_120f`)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++
cmake --build build -j$(nproc)
```

*(Явное указание `/usr/bin/g++` исключает перехват вызова `gcc` обёртками кэша вроде `sccache` внутри `nvcc`.)*

### 2. Установка Python-окружения (`uv`)

```bash
uv sync
# Для кодирования реальных изображений/текста через HuggingFace (FLUX.2 VAE, Qwen3.5-0.8B, DINOv3):
# uv sync --extra ml
```

### 3. Проверка бюджета параметров и запуск инференса / обучения

```bash
# Аудит параметров (390.22M), GMAC и zero-init инвариантов
./build/udit_train --check-budget

# 4-NFE CFG-free бенчмарк на 1024x1024 в FP8
./build/udit_infer --height 1024 --width 1024 --text-len 128 --nfe 4 --precision fp8

# Синтетический шард и тренировка Stage 1 через Python-оркестратор
uv run python scripts/build_dataset_cache.py --synthetic-demo --resolution 256 --output scratch/demo.uditshard
uv run python scripts/train_pipeline.py --config config/stage1_warmup_256.json --shard scratch/demo.uditshard --steps 5 --ema-cpu

# Проверка гейта TAEF2
uv run python scripts/validate_taef2.py --self-test
```

### 4. Автотесты

```bash
ctest --test-dir build --output-on-failure
uv run pytest tests/test_python_pipeline.py --basetemp=scratch/pytest_tmp -v
uv run ruff check scripts tests && uv run ruff format --check scripts tests
```

## Замеры на локальном GPU (`RTX 5060 Ti 8 GB`, CUDA 13.4, `-arch=sm_120f`)

Полная модель **390.22M** (`1024×1024`, латент `[1, 32, 128, 128]`):

| Режим | Конфигурация | Латентность |
|---|---|---:|
| Инференс 4 NFE (DMD2, `L=128`, ~2.34 TMAC) | `bf16` | 580.49 ms (145.12 ms/NFE) |
| Инференс 4 NFE (DMD2, `L=128`, ~2.34 TMAC) | `fp8` | 567.45 ms (141.86 ms/NFE) |
| Инференс 4 NFE (DMD2, `L=128`, ~2.34 TMAC) | `mxfp8` (`sm_120f`) | 558.56 ms (139.64 ms/NFE) |
| Обучение (Fwd+Bwd+Muon+AdamW+EMA, `L=256`, `B=1`) | `fp8` + `grad_checkpoint_dit` + `--ema-cpu` | 1342.9 ms / шаг |
