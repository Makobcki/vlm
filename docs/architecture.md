# Архитектура `U-DiT-0.4B` (Single-Stream)

## 1. Общая топология и контракты данных

`U-DiT-0.4B` — гибридный латентный генератор Text-to-Image, объединяющий свёрточный кодер/декодер `ConvNeXt` на шаге `stride 16` (`64×64` при `1024×1024`) и однопоточное трансформерное ядро `Single-Stream DiT` на шаге `stride 32` (`32×32` при `1024×1024`). Все пространственные разрешения `(H, W)` с кратностью `32px` поддерживаются динамически (произвольные соотношения сторон от `1:3` до `3:1`).

### Внешние замороженные модули (вне бюджета 0.4B)

* **Латентный автоэнкодер:**
  * **Обучение (пре-кэш):** `FLUX.2 VAE` (`AutoencoderKLFlux2`, $f=8, C=32$), форма латента `[B, 32, H/8, W/8]` (на `1024×1024` — `[B, 32, 128, 128]`).
  * **Нормализация FLUX.2:** в нативном `AutoencoderKLFlux2` вместо глобальных скаляров применяется поканальная нормализация `vae.bn` (`running_mean`, `running_var`, `eps=1e-4`) поверх `2×2`-патчей (`128` каналов после `PixelUnshuffle(2)`). Ядро `flux2_latent_norm` в src/kernels/spatial_convnext.cu и утилита `apply_flux2_bn_norm` в scripts/build_dataset_cache.py реализуют эквивалентное субпиксельное преобразование (`c128 = c * 4 + (y & 1) * 2 + (x & 1)`) с прямой и обратной операцией перед декодером.
  * **Инференс:** `TAEF2` актуальной ревизии с исправленной глобальной нормализацией; перед выкаткой проверяется гейтом scripts/validate_taef2.py (инвариант №4).
* **Текстовый энкодер:**
  * `Qwen3.5-0.8B` (заморожен), предпоследний скрытый слой `hidden_states[-2]` без системного промпта, `D_txt = 1024` (настраивается в `UDiTConfig::d_txt`), `L_txt <= 256` с булевой/байтовой маской `attention_mask` (`1` — валидный токен, `0` — pad).

## 2. Внутренний тензорный пайплайн (`NHWC` внутри, `NCHW` на границе)

Внешний вход $x_t$ и выход $\hat{v}$ имеют стандартный формат `NCHW` `[B, 32, H/8, W/8]`. Входной `PixelUnshuffle(2)` переводит данные в `NHWC` `[B, H/16, W/16, 128]`, а выходной `PixelShuffle(2)` возвращает `NCHW` `[B, 32, H/8, W/8]`. Благодаря `NHWC` все pointwise-свёртки `1×1`, `RMSNorm`, модуляции `AdaLN-Single` и `Downsample 2×2` выполняются напрямую как плотные Tensor Core GEMM без промежуточных транспонирований, а `Depthwise 7×7` имеет коалесцированный доступ вдоль `C = 512`.

1. **Текстовая ветка и глобальное условие (`src/engine/udit_model.cu`):**
   * `Text Projector`: `RMSNorm(D_txt) -> Linear(D_txt, 1024)` $\to h_{\text{txt}} \in \mathbb{R}^{B \times L \times 1024}$.
   * `Text Pooler`: `RMSNorm(1024)` $\to$ `Linear(1024, 16)` $\to$ маскированный многоголовый softmax по $L$ (при $L_{\text{valid}} = 0$ во время CFG dropout выдаёт строго `0.0` без `NaN`) $\to$ взвешенная сумма голов $\to$ `Linear(1024, 1024)` $\to c_{\text{pool}} \in \mathbb{R}^{B \times 1024}$.
   * `Global Conditioning`: $e = \text{MLP}_t(\text{Sinusoidal}_{256}(t)) + \text{MLP}_{\text{pool}}(\text{SiLU}(c_{\text{pool}})) \in \mathbb{R}^{B \times 1024}$.
   * `AdaLN-Single`: `SiLU(e) -> Linear(1024, 6144)` для DiT и Text Refiner ($\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2$) и `SiLU(e) -> Linear(1024, 1536)` для ConvNeXt ($\gamma_c, \beta_c, \alpha_c$). Строки весов для всех гейтов $\alpha$ инициализируются нулями.
   * `Text Refiner`: 2 блока трансформера (`D=1024, H=16, d_head=64`, 1D RoPE, QK-RMSNorm, SwiGLU `2560`, модуляция `AdaLN-Single`, двунаправленное внимание с изоляцией pad-токенов).
2. **Input Stem (`stride 8 -> 16`):** `PixelUnshuffle(2)` (`32 -> 128`) $\to$ `Conv3x3(128, 512, pad=1)`.
3. **Encoder ConvNeXt (`stride 16`, 8 блоков):** `dw 7×7 (C=512)` $\to$ `RMSNorm + AdaLN` $\to$ `pw1 (512->2048)` $\to$ `GELU` $\to$ `pw2 (2048->512)` $\to$ гейтированный резидуал с таблицей `[3, 512]`. Выход $h_{\text{enc64}}$ сохраняется для skip-слияния.
4. **Downsample (`stride 16 -> 32`):** `Conv2x2(512, 1024, stride=2)` $\to$ последовательность $h_{\text{img}} \in \mathbb{R}^{B \times N_{\text{img}} \times 1024}$ ($N_{\text{img}} = (H/32)(W/32)$).
5. **Core Single-Stream DiT (`stride 32`, 26 блоков `0..25`):**
   * Конкатенация $Z_0 = [h_{\text{txt}}, h_{\text{img}}] \in \mathbb{R}^{B \times (L + N_{\text{img}}) \times 1024}$.
   * В каждом блоке: `Pre-RMSNorm + AdaLN-Single` (таблица `[6, 1024]`), `Joint Self-Attention` (`D=1024, H=16, d_head=64`, без bias, QK-RMSNorm, 3D-mRoPE, FlashAttention `sm_120f`), `SwiGLU` (`1024 -> 2560 -> 1024`, без bias).
   * **Аддитивные U-Skip связи:** для $i \in \{0 \dots 12\}$ выход $Z_{\text{out}}^{(i)}$ прибавляется на входе блока $25 - i$ с обучаемым поканальным гейтом $g_i \in \mathbb{R}^{1024}$ (`init = 0.0`) строго по визуальному срезу `[:, L:, :]` (`uskip_visual_only = true`).
   * После блока `9` (0-indexed) при обучении снимается визуальный срез для REPA (`Conv1x1(1024, 4*D_dino) -> PixelShuffle(2) -> SiLU -> Conv1x1(D_dino, D_dino)`).
6. **Upsample и Skip Fusion (`stride 32 -> 16`):** отбрасываются текстовые токены `[:, :L, :]` $\to$ `Conv1x1(1024, 2048)` $\to$ `PixelShuffle(2)` (`512`) $\to$ `concat` с $h_{\text{enc64}}$ (`1024`) $\to$ `RMSNorm(1024)` $\to$ `Conv1x1(1024, 512)`.
7. **Decoder ConvNeXt (`stride 16`, 8 блоков):** структура идентична Encoder; выходы блоков `3` и `7` используются для 1-в-1 дистилляции признаков `FLUX.2-klein-4B` (`Conv1x1(512, 3072)`) без ресемплинга.
8. **Output Head (`stride 16 -> 8`):** `RMSNorm(512)` + финальная модуляция `AdaLN` (`table [2, 512]` поверх глобальных $\gamma_c, \beta_c$) $\to$ `Conv3x3(512, 128, pad=1)` (zero-init) $\to$ `PixelShuffle(2)` $\to \hat{v} \in \mathbb{R}^{B \times 32 \times H/8 \times W/8}$.

## 3. Спецификация 3D-mRoPE (`d_head = 64`, разбиение `(16, 24, 24)`)

Реализовано в `qk_rmsnorm_3d_mrope_fwd` / `bwd` (src/kernels/norm_adaln_rope.cu):

* **Ось 0 (`16` dims = 8 пар):** текстовая позиция $p_{\text{txt}}$. Для текстовых токенов $p_{\text{txt}} = l \in \{0 \dots L-1\}$; для всех визуальных токенов $p_{\text{txt}} = L_{\text{valid}}[b] = \sum_{l=0}^{L-1} \mathbb{I}[\text{mask}_{b,l} \neq 0]$. Использование $L_{\text{valid}}[b]$ вместо длины паддинга $L$ совпадает с $p_{\text{txt}} = L$ на непаддированных последовательностях и одновременно гарантирует полную инвариантность визуальных выходов к длине батч-паддинга.
* **Оси 1 и 2 (`24 + 24` dims = 12 + 12 пар):** центрированные пространственные координаты $y = (r + 0.5) - H_{32}/2$, $x = (c + 0.5) - W_{32}/2$ для визуальной сетки и $(0, 0)$ для текстовых токенов.
* **Перенос разрешений `512px -> 1024px`:** при $G = \max(H_{32}, W_{32}) > 16$ (`rope_base_grid = 16`) к пространственным осям применяется NTK-aware ($\theta' = \theta \cdot s^{d/(d-2)}$) или YaRN-скейлинг частот с температурной коррекцией $m = 0.1 \ln s + 1$.

## 4. Точный бюджет параметров и вычислений

Подсчёт верифицируется функцией `UDiTModel::audit_parameter_budget()` в src/engine/udit_model.cu и тестом №2 в tests/test_udit_cuda.cu (`D_txt = 1024`, `1024×1024`):

| Модуль | Параметры (точно) | Параметры (M) | Доля | GMAC (`L=256`) |
|---|---:|---:|---:|---:|
| Input Stem + Output Head | 1 181 824 | 1.18M | 0.30% | 4.8 |
| Down / Up + Skip Fusion | 4 723 200 | 4.72M | 1.21% | 6.4 |
| ConvNeXt (Enc 8 + Dec 8) | 34 029 568 | 34.03M | 8.72% | 139.1 |
| Core Single-Stream DiT (26 + 13 U-Skip) | 313 803 776 | 313.80M | 80.42% | 488.6 |
| Text Proj + Pool + Refiner (2 блока) | 26 255 360 | 26.26M | 6.73% | 6.4 |
| Conditioning (`AdaLN-Single`) | 10 226 688 | 10.23M | 2.62% | ~0.1 |
| **Итого Backbone** | **390 220 416** | **390.22M** | **100%** | **~645.4 (~0.65 TMAC)** |

При `L = 128` стоимость шага составляет **~585 GMAC (0.58 TMAC)**; 4 шага DMD2 без CFG требуют **2.3–2.6 TMAC** на изображение `1024×1024`. Вспомогательные головы (`aux.repa.*`, `aux.distill.*`, `aux.dmd2_disc.*`) вынесены в группу `AUX_TRAIN_HEADS` и автоматически исключаются при экспорте чекпоинтов.

## 5. Режим R&D v1.1: Looped-DiT

Включается флагом `looped_dit_v11 = true` (config/ablation_v1_1_looped_512.json):

1. Средние блоки `9..16` (8 блоков) выполняются дважды, давая **34 эффективных прохода DiT** при всего `2048` дополнительных параметрах (`cond.iter_emb [2, 1024]`, zero-init).
2. На каждой итерации цикла `it in {0, 1}` в `AdaLN-Single` подаётся `e + iter_emb[it]`.
3. Внутренние U-Skip связи `9..12 <-> 16..13` автоматически отключаются в расписании `dit_schedule_`, оставляя только внешний контур `0..8 <-> 25..17`.

## 6. Пять инженерных инвариантов (контроль в коде)

1. **Ограничение прогрева Stage 1 (256px):** лимит `max_warmup_steps` проверяется в `UDiTTrainer::step_stage1_2` (src/engine/udit_trainer.cu) и `validate_stage_invariants` (scripts/train_pipeline.py).
2. **Zero-init критических выходов:** `out.conv.weight/bias`, строки $\alpha_1, \alpha_2, \alpha_c$ в `cond.adaln_dit/conv`, строки $\alpha$ в послойных `adaln_tbl` и все 13 гейтов `dit.uskip.*.gate` инициализируются нулями и проверяются методом `verify_zero_init_invariants()`.
3. **Изоляция pad-токенов и пустых промптов CFG:** проверено в `flash_attn_sm120f.cu`, `norm_adaln_rope.cu`, PyTorch-модели `scripts/udit_train/model.py` (включая `NaN`/`Inf` в паддинге и `seq_len = 0`) и тестах `tests/test_udit_cuda.cu` (тесты №4, №10) + `tests/test_udit_training.py`.
4. **Ревизия TAEF2:** валидируется гейтом scripts/validate_taef2.py (насыщенность HSV, RMS-контраст яркости, PSNR, дрейф каналов).
5. **Лицензия учителя Stage 3:** проверено, что `FLUX.2-klein-4B` распространяется под Apache-2.0; в коде дополнительно стоит явный предохранитель `teacher_license_confirmed`.
