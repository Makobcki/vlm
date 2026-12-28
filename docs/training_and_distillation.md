# Пайплайн обучения, дистилляции и инференса `U-DiT-0.4B`

## 1. Подготовка данных и пре-кэш (`.uditshard`)

Скрипт scripts/build_dataset_cache.py реализует офлайн-подготовку датасета (30–50M пар `(image, caption)` в продакшн-прогоне, а также `--synthetic-demo` для локальной отладки):

* **Aspect Ratio Bucketing:** `generate_ar_buckets(base_res, step=32)` строит бакеты с соотношением сторон от `1:3` до `3:1`, округлённые до кратности `32px`.
* **Двойная разметка и CFG dropout:** для каждого примера случайно выбирается короткий теговый или плотный описательный промпт (`50/50`), с долей `5–10%` типографического подмножества и вероятностью `10%` обнуления текста (`attention_mask = 0`, пустая строка) для обучения CFG.
* **Кодирование замороженными моделями:**
  * `FLUX.2 VAE` (`AutoencoderKLFlux2`) + `apply_flux2_bn_norm` (128-канальная `vae.bn` нормализация) $\to$ BF16 латент `[32, H/8, W/8]`.
  * `Qwen3.5-0.8B` (`hidden_states[-2]`, без системного промпта) $\to$ BF16 `[L, 1024]` + `uint8` `attention_mask [L]`.
  * Опционально `DINOv3` (`patch_size=16`, с отбрасыванием CLS и register-токенов) $\to$ BF16 `[H/16, W/16, D_dino]` для REPA.
* **Бинарный формат `.uditshard`:** читается напрямую C++/CUDA-классом `ShardDatasetReader` (src/engine/udit_trainer.cu) без накладных расходов Python в горячем цикле обучения.

## 2. Целевые функции и гибридный оптимизатор

Реализовано в src/kernels/optim_losses.cu и src/engine/udit_trainer.cu:

1. **Rectified Flow с разрешающим сдвигом:**
   * $u \sim \mathcal{N}(0, 1)$, $t = \sigma(u)$, $t' = \frac{\alpha t}{1 + (\alpha - 1) t}$ ($\alpha = 1.0$ на 256px, $2.0$ на 512px, $3.0$ на 1024px).
   * $x_{t'} = (1 - t') x_0 + t' \epsilon$, $v_{\text{target}} = \epsilon - x_0$, $\mathcal{L}_{\text{RF}} = \text{MSE}(\hat{v}, v_{\text{target}})$.
2. **REPA с `DINOv3`:**
   * Подключается к визуальным токенам после 9-го блока Core DiT (0-indexed).
   * Проектор `Conv1x1(1024, 4*D_dino) -> PixelShuffle(2) -> SiLU -> Conv1x1(D_dino, D_dino)` переводит сетку `32×32` в `64×64` (`H/16 × W/16`).
   * Лосс $\mathcal{L}_{\text{REPA}} = 1 - \cos(\hat{f}, f_{\text{DINOv3}})$, вес $\lambda_{\text{REPA}} = 0.5$ на Stage 1–2 с затуханием к `0.0` в Stage 3.
3. **Дистилляция от `FLUX.2 [klein] 4B` (Stage 3):**
   * Лицензия `FLUX.2-klein-4B` проверена — Apache 2.0; в конфиге требуется явный флаг `teacher_license_confirmed: true`.
   * Выходной Velocity Matching: MSE между $\hat{v}_{\text{student}}$ и $\hat{v}_{\text{teacher}}^{\text{CFG}}$.
   * Признаковый Feature Matching на сетке `64×64`: выходы блоков `3` и `7` `Decoder ConvNeXt` проецируются через `Conv1x1(512, 3072)` напрямую в пространство `FLUX.2-klein-4B` (`24 × 128 = 3072`) без пространственного ресемплинга с лоссом $(1 - \cos) + \|\hat{p} - \hat{t}\|_2^2$.
4. **DMD2 (Stage 4 — сжатие до 4 NFE без CFG):**
   * On-policy backward simulation: студент прогоняет траекторию Эйлера до выбранного шага $k \in \{0..3\}$ и дифференцируемо предсказывает $\hat{x}_0$.
   * Замороженный учитель $\mu_{\text{real}}$ (с CFG) и обучаемый фейковый критик $\mu_\psi$ оценивают зашумлённый $\hat{x}_0$ в точке $t_{\text{dmd}}$, формируя градиент распределения $g_{\text{DMD}} = t_{\text{dmd}}(\hat{v}_{\text{real}}^{\text{CFG}} - \hat{v}_{\text{fake}})$.
   * Обновления критика выполняются по правилу TTUR (`dmd2_ttur_critic_steps = 5`) с RF-лоссом на синтетических примерах и логистическим GAN-лоссом на голове `aux.dmd2_disc`.
5. **Гибридный оптимизатор `Muon + AdamW` + `EMA`:**
   * **Muon (5 итераций Ньютона–Шульца, `lr=1e-3`, `wd=0.01`, Nesterov `0.95`):** все 2D-матрицы (`Q, K, V, O`, `W_gate, W_up, W_down`, pointwise `1×1` в ConvNeXt/Upsample/Skip). Критическая деталь реализации: сшитые для ускорения GEMM матрицы `w_qkv` (`[3D, D]`) и `w_gate_up` (`[2*2560, D]`) ортогонализуются в `muon_ns5_step_cuda` **по отдельным логическим срезам** (`muon_num_slices = 3` и `2`), чтобы избежать спектрального смешивания Q/K/V и Gate/Up.
   * **AdamW (`lr=1e-4`, $\beta=(0.9, 0.95)$, `wd=0.01`):** `AdaLN`, `RMSNorm`, `dw 7×7`, `Stem/Out Conv3x3`, `Downsample Conv2x2`, `Text Proj/Pool`, гейты `U-Skip`, смещения.
   * **EMA:** скользящее среднее весов с расписанием затухания `0.999 -> 0.9999` (с опцией выгрузки в хостовую RAM `--ema-cpu`).

## 3. Конфигурации стадий обучения

### Нативный CUDA-тренер (`config/*.json`)

| Стадия | Конфиг | Разрешение | Сдвиг $\alpha$ | Лоссы |
|---|---|---|---|---|
| Stage 1: Warmup | config/stage1_warmup_256.json | 256px | 1.0 | $\mathcal{L}_{\text{RF}} + 0.5\,\mathcal{L}_{\text{REPA}}$ (лимит `max_warmup_steps=15000`) |
| Stage 2: Core Pretrain | config/stage2_pretrain_512.json | 512px | 2.0 | $\mathcal{L}_{\text{RF}} + 0.5\,\mathcal{L}_{\text{REPA}}$ |
| Stage 3: High-Res + Distill | config/stage3_highres_distill_1024.json | 1024px | 3.0 | $\mathcal{L}_{\text{RF}} + \mathcal{L}_{\text{teacher\_v}} + \mathcal{L}_{\text{feat\_64}} + \lambda_{\text{REPA}}\mathcal{L}_{\text{REPA}}$ |
| Stage 4: DMD2 | config/stage4_dmd2_1024.json | 1024px | 3.0 | DMD2 (4 NFE без CFG) + TTUR критик + GAN |
| v1.1 R&D Абляция | config/ablation_v1_1_looped_512.json | 512px | 2.0 | Looped-DiT (34 эффективных блока) поверх Stage 2 |

### PyTorch / Triton 8 GB VRAM стек (`scripts/train_udit.py` + `scripts/ram_server.py`)

Для обучения на локальной RTX 5060 Ti 8 GB VRAM (`global_batch_size = 256`) используются конфигурации `configs/train/*.yaml`:

| Стадия | Конфиг | Разрешение | `micro_bs × accum` | Masking / REPA | `fp8_linear` / `grad_ckpt` |
|---|---|---|---:|---|---|
| Stage 1 (8 GB) | `configs/train/stage1_512_mask75_8gb.yaml` | 512px | `8 × 32` | `75%` / `0.5` | `true` / `none` (~4.4 GB VRAM) |
| Stage 2a (8 GB) | `configs/train/stage2a_512_mask65_8gb.yaml` | 512px | `4 × 64` | `65%` / `0.5` | `true` / `none` (~3.2 GB VRAM) |
| Stage 2b (8 GB) | `configs/train/stage2b_512_unmasked_8gb.yaml` | 512px | `2 × 128` | `0%` / `0.5 → 0.0` | `true` / `none` (~3.0 GB VRAM) |
| Stage 3 (Colab A100) | `configs/train/stage3_1024_colab_a100.yaml` | 1024px | `4 × 64` | `0%` / `0.0` | `false` (SM80) / `dit_only` |

Ключевые инженерные компоненты 8 GB стека (`scripts/udit_train/*`):
* **Triton `FastFP8Linear` и фьюзинг (`fp8_linear.py`, `model.py`):** кэшируемые пошагово веса FP8 E4M3 с pre-sync быстрым путём (0 `aten::item` и 0 `udit::ensure_fp8_weight` в скомпилированных блоках), persistent 72-CTA `amax`, single-erf L2-staged E4M3FN GELU backward, fused ConvNeXt/SwiGLU/U-Skip+RMSNorm+AdaLN и инлайн varlen FlashAttention через `@triton_op` (0 graph breaks, 0 рекомпиляций).
* **Оптимизатор и Dual CPU EMA (`optimizers.py`, `ema.py`):** Triton Philox stochastic rounding (~400 GB/s), `BF16Muon` с 1D upper-triangle + L2-swizzled NS-5 в FP32-аккумуляции (`out_dtype=tl.float32`, overflow-safe Blue's norm), `AdamW8bit` с сохранением dtype состояния при `load_state_dict`, асинхронный `DualCPUEMA` (BF16+SR на AVX2+FMA C-ядре, 0 GB VRAM).
* **LAN RAM-сервер и деквантование (`ram_server.py`, `wire.py`, `lan_dataset.py`):** потоковый HTTP/1.1 `socket.sendmsg` scatter-gather сервер с карантином битых шардов и лимитом соединений, пул переиспользуемых pinned slab-буферов с одиночным `cudaMemcpyAsync` H2D, fused Triton FP8→BF16 деквантование и перекрытие через выделенный `prefetch_stream` (>800 MB/s loopback, `max_abs_err = 0.0`).
* **Надёжные чекпоинты (`checkpointing.py`):** атомарная запись (`tmp` + `fsync` + `os.replace` + dir `fsync`), числовая сортировка шагов (`>= 1M`), сохранение/восстановление CPU/CUDA/Python RNG и отложенное удаление при активной облачной загрузке `AsyncCloudBackup`.

## 4. Экспорт весов и валидация `TAEF2` перед инференсом

* Экспорт чистого `390.22M` чекпоинта (без обучающих голов `aux.*`) в `.safetensors`:
  ```bash
  uv run python scripts/export_safetensors.py model.udit model.safetensors
  ```
* Гейт проверки цветовой насыщенности и контраста `TAEF2` против `FLUX.2 VAE` на `1024px`:
  ```bash
  uv run python scripts/validate_taef2.py --ref-npy flux2_1024.npy --cand-npy taef2_1024.npy
  ```
  Скрипт проверяет коэффициент насыщенности HSV (`[0.92, 1.08]`), отношение RMS-контраста яркости (`[0.92, 1.08]`), PSNR (`>= 24 dB`) и дрейф средних/СКО каналов (`<= 0.04`), возвращая ненулевой код выхода при деградации цвета.
