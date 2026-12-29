#!/usr/bin/env python3
"""8GB VRAM Trainer for U-DiT-0.4B (Token Masking + REPA-64 + BF16 Muon + Dual CPU EMA).

Usage:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/train_udit.py \
        --config configs/train/stage1_512_mask75_8gb.yaml \
        --lan-url http://192.168.1.50:8080
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from udit_train.checkpointing import (  # noqa: E402
    AsyncCloudBackup,
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from udit_train.ema import DualCPUEMA  # noqa: E402
from udit_train.lan_dataset import FP8BatchIterableDataset, dequantize_batch_on_gpu  # noqa: E402
from udit_train.model import (  # noqa: E402
    UDiTConfig,
    UDiTModel,
    compute_masked_repa_loss,
    compute_weighted_rf_loss,
)
from udit_train.optimizers import HybridOptimizer  # noqa: E402
from udit_train.schedules import (  # noqa: E402
    LinearSchedule,
    WSDSchedule,
    sample_stratified_logit_normal_t,
)
from udit_train.validator import run_validation_step  # noqa: E402

logger = logging.getLogger(__name__)


def _apply_cfg_dropout(
    text_emb: torch.Tensor,
    text_mask: torch.Tensor,
    null_emb_gpu: torch.Tensor,
    drop_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace selected samples' text embeddings with precomputed `null_text_emb` for CFG.

    Executed branchlessly on-device (no `.item()` CPU-GPU sync).
    """
    if drop_prob <= 0.0:
        return text_emb, text_mask
    bs, seq_len, d_txt = text_emb.shape
    if bs == 0:
        return text_emb, text_mask

    if generator is not None and generator.device != text_emb.device:
        rand_vals = torch.rand(bs, device=generator.device, generator=generator).to(
            device=text_emb.device
        )
    else:
        rand_vals = torch.rand(bs, device=text_emb.device, generator=generator)
    drop = rand_vals < drop_prob

    null_2d = (
        null_emb_gpu.squeeze(0)
        if null_emb_gpu.ndim == 3 and null_emb_gpu.shape[0] == 1
        else null_emb_gpu
    )
    if null_2d.ndim != 2 or int(null_2d.shape[1]) != d_txt:
        raise ValueError(
            f"Expected null_emb shape [L_null, {d_txt}], got {tuple(null_emb_gpu.shape)}"
        )
    null_dev = null_2d.to(device=text_emb.device, dtype=text_emb.dtype)
    l_null = int(null_dev.shape[0])
    target_l = max(seq_len, l_null)
    if target_l > seq_len:
        base_emb = torch.zeros((bs, target_l, d_txt), device=text_emb.device, dtype=text_emb.dtype)
        base_emb[:, :seq_len, :] = text_emb
        base_mask = torch.zeros((bs, target_l), device=text_mask.device, dtype=text_mask.dtype)
        base_mask[:, :seq_len] = text_mask
    else:
        base_emb = text_emb
        base_mask = text_mask

    if l_null == target_l:
        null_padded = null_dev.unsqueeze(0)
        null_mask = torch.ones((1, target_l), device=text_mask.device, dtype=text_mask.dtype)
    else:
        null_padded = torch.zeros(
            (1, target_l, d_txt), device=text_emb.device, dtype=text_emb.dtype
        )
        if l_null > 0:
            null_padded[0, :l_null, :] = null_dev
        null_mask = torch.zeros((1, target_l), device=text_mask.device, dtype=text_mask.dtype)
        if l_null > 0:
            null_mask[0, :l_null] = 1

    drop_mask = drop.to(device=text_mask.device) if drop.device != text_mask.device else drop
    new_emb = torch.where(drop.view(bs, 1, 1), null_padded, base_emb)
    new_mask = torch.where(drop_mask.view(bs, 1), null_mask, base_mask)
    return new_emb, new_mask


def _load_null_emb(path: str | Path | None, d_txt: int, device: torch.device) -> torch.Tensor:
    p = Path(path) if path else None
    if p is not None and p.is_file():
        data = torch.load(p, map_location="cpu", weights_only=False)
        emb = data["emb"] if isinstance(data, dict) else data
        return emb.to(device=device, dtype=torch.bfloat16).contiguous()
    logger.warning("null_text_emb.pt not found at %s; using single zero vector for CFG dropout.", p)
    return torch.zeros((1, d_txt), device=device, dtype=torch.bfloat16)


def _load_yaml_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in YAML config {path}")
    return raw


def _build_udit_config(cfg: dict[str, Any]) -> UDiTConfig:
    mcfg = cfg.get("model", {})
    if mcfg.get("micro_test", False):
        uc = UDiTConfig.micro_test()
    else:
        uc = UDiTConfig()
    for key in (
        "latent_channels",
        "d_txt",
        "c_conv",
        "conv_expansion",
        "n_enc_conv",
        "n_dec_conv",
        "d_model",
        "n_heads",
        "d_head",
        "d_ffn",
        "n_dit_blocks",
        "n_text_refiner",
        "time_sin_dim",
        "d_dino",
        "repa_tap_block",
        "enable_repa",
        "uskip_visual_only",
        "rope_base_grid",
        "rope_theta",
        "rope_scaling",
        "grad_checkpointing",
        "fp8_linear",
    ):
        if key in mcfg:
            setattr(uc, key, mcfg[key])
    uc.validate()
    return uc


def _parse_hw(text: str) -> tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected HxW format, got {text!r}")
    return int(parts[0]), int(parts[1])


def train(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full U-DiT-0.4B training loop and return final summary metrics."""
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    opt_cfg = cfg.get("optimizer", {})
    ema_cfg = cfg.get("ema", {})
    ckpt_cfg = cfg.get("checkpoint", {})
    val_cfg = cfg.get("validation", {})

    # CLI overrides
    source = args.source or str(data_cfg.get("source", "lan"))
    lan_url = args.lan_url or str(data_cfg.get("lan_url", "http://127.0.0.1:8080"))
    resolution = int(args.res or data_cfg.get("resolution", 512))
    micro_bs = int(args.micro_batch_size or train_cfg.get("micro_batch_size", 4))
    grad_accum = int(args.grad_accum_steps or train_cfg.get("grad_accum_steps", 64))
    max_steps = args.max_steps if args.max_steps is not None else int(train_cfg.get("max_steps", 0))
    compile_model = (
        bool(args.compile)
        if args.compile is not None
        else bool(cfg.get("model", {}).get("compile_model", False))
    )
    use_fp8_linear = (
        bool(args.fp8_linear)
        if args.fp8_linear is not None
        else bool(cfg.get("model", {}).get("fp8_linear", False))
    )
    if args.grad_checkpointing:
        cfg.setdefault("model", {})["grad_checkpointing"] = args.grad_checkpointing
    if args.fp8_linear is not None:
        cfg.setdefault("model", {})["fp8_linear"] = bool(args.fp8_linear)
    if args.mask_ratio is not None:
        train_cfg["mask_ratio_start"] = float(args.mask_ratio)
        train_cfg["mask_ratio_end"] = float(args.mask_ratio)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    seed = int(train_cfg.get("seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        else:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)
        # Keep background DualCPUEMA lerp_ on 1 CPU thread so OpenMP never starves main/autograd
        # kernel-launch threads on 4-core hosts (e.g. i3-12100F).
        torch.set_num_threads(1)

    # Build canonical U-DiT-0.4B in BF16 (~0.78 GB VRAM)
    model_cfg = _build_udit_config(cfg)
    raw_model = UDiTModel(model_cfg).to(device=device, dtype=torch.bfloat16)
    budget = raw_model.audit_parameter_budget()
    logger.info(
        "U-DiT-0.4B ready on %s | backbone=%d (muon=%d, adamw=%d, mask_tok=%d, repa=%d) | "
        "grad_ckpt=%s | zero_init=%s",
        device,
        budget["backbone_total"],
        budget["muon_params"],
        budget["adamw_backbone_params"],
        budget["mask_token"],
        budget["aux_repa"],
        model_cfg.grad_checkpointing,
        raw_model.verify_zero_init(),
    )

    n_fp8 = 0
    if use_fp8_linear and device.type == "cuda":
        n_fp8 = raw_model.enable_fp8_linear()
        logger.info("Enabled Triton FastFP8Linear on %d linear layers", n_fp8)

    if use_fp8_linear and device.type == "cuda" and raw_model.has_direct_grad_accum():
        raw_model.set_direct_grad_accum(True)
        logger.info(
            "Enabled direct BF16 gradient accumulation (cuBLASLt MXFP8 beta=1.0 + native dwconv7x7)"
        )

    model: torch.nn.Module = raw_model
    if compile_model and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = max(
            64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
        )
        raw_model.compile_blocks(dynamic=True)
        logger.info("Enabled regional block torch.compile(dynamic=True) with cache_size_limit=64")

    # Hybrid optimizer (BF16 Muon + SR, AdamW8bit or StochasticBF16AdamW fallback)
    fp32_master = bool(opt_cfg.get("fp32_master_weights", False))
    optimizer = HybridOptimizer(
        raw_model,
        muon_lr=float(opt_cfg.get("muon_lr", 1e-3)),
        muon_momentum=float(opt_cfg.get("muon_momentum", 0.95)),
        muon_ns_steps=int(opt_cfg.get("muon_ns_steps", 5)),
        adamw_lr=float(opt_cfg.get("adamw_lr", 1e-4)),
        adamw_betas=(
            float(opt_cfg.get("adamw_beta1", 0.9)),
            float(opt_cfg.get("adamw_beta2", 0.95)),
        ),
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
        fp32_master_weights=fp32_master,
        grad_clip_norm=float(opt_cfg.get("grad_clip_norm", 1.0)),
        use_8bit_adamw=bool(opt_cfg.get("use_8bit_adamw", True)),
    )
    logger.info(
        "Optimizer ready: BF16Muon (fp32_master=%s) + %s",
        fp32_master,
        optimizer.adamw_backend,
    )

    # Dual CPU EMA (0.999 & 0.9997, 0 GB VRAM); BF16+SR by default to halve host RAM.
    ema_dtype_str = str(ema_cfg.get("dtype", "bfloat16")).strip().lower()
    if ema_dtype_str in ("bfloat16", "bf16"):
        ema_dtype = torch.bfloat16
    elif ema_dtype_str in ("float32", "fp32"):
        ema_dtype = torch.float32
    else:
        raise ValueError(
            f"Unsupported ema.dtype={ema_dtype_str!r}; expected 'bfloat16' or 'float32'."
        )

    stop_event = threading.Event()
    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint: Any = None
    prev_sigterm: Any = None
    ema: DualCPUEMA | None = None
    cloud_backup: AsyncCloudBackup | None = None
    dataset: FP8BatchIterableDataset | None = None

    try:
        ema = DualCPUEMA(
            raw_model,
            decays=(
                float(ema_cfg.get("decay_fast", 0.999)),
                float(ema_cfg.get("decay_slow", 0.9997)),
            ),
            update_every=int(ema_cfg.get("update_every", 10)),
            dtype=ema_dtype,
            async_update=(device.type == "cuda"),
        )
        logger.info("DualCPUEMA ready: dtype=%s async=%s", ema_dtype, device.type == "cuda")

        # WSD LR schedule + linear schedules for REPA weight & mask_ratio
        wsd_cfg = opt_cfg.get("wsd", {})
        wsd = WSDSchedule(
            warmup_steps=int(wsd_cfg.get("warmup_steps", 2000)),
            decay_steps=int(wsd_cfg.get("decay_steps", 0)),
            decay_start_step=wsd_cfg.get("decay_start_step"),
            min_lr_ratio=float(wsd_cfg.get("min_lr_ratio", 0.0)),
        )

        mask_start = float(train_cfg.get("mask_ratio_start", train_cfg.get("mask_ratio", 0.0)))
        mask_end = float(train_cfg.get("mask_ratio_end", mask_start))
        mask_steps = int(train_cfg.get("mask_decay_steps", max_steps or 100000))
        mask_sched = LinearSchedule(mask_start, mask_end, mask_steps)

        repa_start = float(train_cfg.get("repa_weight_start", train_cfg.get("repa_weight", 0.0)))
        repa_end = float(train_cfg.get("repa_weight_end", repa_start))
        repa_steps = int(train_cfg.get("repa_decay_steps", max_steps or 100000))
        repa_sched = LinearSchedule(repa_start, repa_end, repa_steps)

        mask_loss_weight = float(train_cfg.get("mask_loss_weight", 0.1))
        shift_alpha = float(train_cfg.get("alpha", 2.0))
        cfg_dropout = float(train_cfg.get("cfg_dropout", 0.10))
        log_every = max(1, int(args.log_every or train_cfg.get("log_every", 10)))

        # Resume or --init-from
        ckpt_dir = Path(args.ckpt_dir or ckpt_cfg.get("dir", "outputs/checkpoints"))
        step = 0
        seen_images = 0
        if args.init_from:
            load_training_checkpoint(
                args.init_from, raw_model, optimizer=None, ema=ema, wsd=None, init_from_only=True
            )
            raw_model.refresh_fp8_weights()
        elif args.resume:
            resume_path = (
                find_latest_checkpoint(ckpt_dir) if args.resume == "auto" else Path(args.resume)
            )
            if resume_path is not None and resume_path.is_file():
                resumed = load_training_checkpoint(
                    resume_path, raw_model, optimizer=optimizer, ema=ema, wsd=wsd
                )
                step = int(resumed["step"])
                seen_images = int(resumed["seen_images"])
                raw_model.refresh_fp8_weights()
            else:
                logger.info(
                    "No checkpoint found for --resume=%s; starting from step 0.", args.resume
                )

        if args.decay_steps is not None and args.decay_steps > 0:
            wsd.start_decay(at_step=step, decay_steps=int(args.decay_steps))
            logger.info(
                "Activated WSD linear decay at step=%d over %d steps.", step, args.decay_steps
            )

        # Precomputed empty prompt embedding (no Qwen3.5 in training RAM/VRAM!)
        null_emb_path = args.null_emb or data_cfg.get(
            "null_text_emb", "pipeline_state/null_text_emb.pt"
        )
        null_emb_gpu = _load_null_emb(null_emb_path, model_cfg.d_txt, device)

        # Streaming dataset (with background prefetch thread & interruptible LAN wait)
        lan_wait_timeout_sec = float(data_cfg.get("lan_wait_timeout_sec", 600.0))
        syn_hw = _parse_hw(args.synthetic_hw) if args.synthetic_hw else (resolution, resolution)
        syn_has_dino = (resolution < 1024) if args.synthetic_no_dino is False else False
        dataset = FP8BatchIterableDataset(
            source=source,
            micro_batch_size=micro_bs,
            resolution=resolution,
            lan_url=lan_url,
            local_tar_dir=args.local_tar_dir or data_cfg.get("local_tar_dir"),
            remote=args.remote or str(data_cfg.get("remote", "gdrive:udit_fp8_dataset")),
            pipeline_config=args.pipeline_config,
            prefetch_batches=int(data_cfg.get("prefetch_batches", 6)),
            pin_memory=(device.type == "cuda"),
            lan_wait_timeout_sec=lan_wait_timeout_sec,
            external_stop_event=stop_event,
            seed=seed + step,
            synthetic_hw=syn_hw,
            synthetic_has_dino=syn_has_dino and bool(model_cfg.enable_repa),
            synthetic_text_len=int(data_cfg.get("synthetic_text_len", 32)),
        )
        loader = DataLoader(dataset, batch_size=None, num_workers=0)
        data_iter = iter(loader)

        # Optional async cloud backup
        cloud_enabled = (not args.no_cloud) and bool(ckpt_cfg.get("cloud_backup_enabled", False))
        cloud_backup = AsyncCloudBackup(args.pipeline_config, enabled=cloud_enabled)

        save_every_steps = int(ckpt_cfg.get("save_every_steps", 500))
        save_every_minutes = float(ckpt_cfg.get("save_every_minutes", 30.0))
        save_every_sec = save_every_minutes * 60.0
        if "cloud_backup_every_minutes" in ckpt_cfg:
            cloud_backup_every_minutes = float(ckpt_cfg["cloud_backup_every_minutes"])
        else:
            cloud_backup_every_minutes = float(ckpt_cfg.get("cloud_backup_every_hours", 8.0)) * 60.0
        backup_every_sec = cloud_backup_every_minutes * 60.0
        keep_last_k = int(ckpt_cfg.get("keep_last_k", 3))

        logger.info(
            "Checkpointing: dir=%s | save_every_steps=%d | save_every_minutes=%.1f | "
            "cloud_backup_every_minutes=%.1f (enabled=%s) | keep_last_k=%d | "
            "save_on_interrupt=True",
            ckpt_dir.resolve(),
            save_every_steps,
            save_every_minutes,
            cloud_backup_every_minutes,
            cloud_enabled,
            keep_last_k,
        )

        val_every_steps = int(val_cfg.get("every_steps", 1000))
        val_every_sec = float(val_cfg.get("every_hours", 8.0)) * 3600.0
        val_output_dir = Path(args.val_dir or val_cfg.get("output_dir", "outputs/val"))
        val_prompts_path = val_cfg.get("prompts_path", "pipeline_state/val_prompts.pt")
        val_steps_nfe = int(args.val_nfe or val_cfg.get("nfe_steps", 25))
        val_cfg_scale = float(val_cfg.get("cfg_scale", 4.5))
        val_max_prompts = args.val_max_prompts or val_cfg.get("max_prompts")

        last_save_t = time.monotonic()
        last_backup_t = time.monotonic()
        last_val_t = time.monotonic()
        last_saved_step = step
        first_step_rec: dict[str, Any] | None = None
        last_step_rec: dict[str, Any] | None = None
        max_peak_vram_gb = 0.0
        val_results: list[dict[str, Any]] = []

        use_async_metrics = device.type == "cuda"
        metrics_pinned: list[torch.Tensor] = []
        metrics_events: list[Any] = []
        step_start_evs: list[Any] = []
        step_end_evs: list[Any] = []
        next_metric_slot = 0
        pending_log: dict[str, Any] | None = None
        if use_async_metrics:
            for _ in range(2):
                try:
                    buf = torch.empty(5, dtype=torch.float32, pin_memory=True)
                except RuntimeError:
                    buf = torch.empty(5, dtype=torch.float32)
                metrics_pinned.append(buf)
                metrics_events.append(torch.cuda.Event())
                step_start_evs.append(torch.cuda.Event(enable_timing=True))
                step_end_evs.append(torch.cuda.Event(enable_timing=True))

        def _emit_log_record(
            meta: dict[str, Any],
            sum_rf: float,
            sum_repa: float,
            sum_total: float,
            gn_muon: float,
            gn_adamw: float,
            dt: float,
            vram_gb: float,
            peak_gb: float,
        ) -> None:
            nonlocal first_step_rec, last_step_rec, max_peak_vram_gb
            s_step = int(meta["step"])
            s_seen = int(meta["seen_images"])
            s_repa_count = int(meta["repa_count"])
            s_imgs = int(meta["imgs_this_step"])
            s_hw = meta["last_hw"]
            avg_rf = sum_rf / float(grad_accum)
            avg_repa = (sum_repa / float(s_repa_count)) if s_repa_count > 0 else 0.0
            avg_total = sum_total / float(grad_accum)
            dt_safe = max(1e-6, dt)
            rec = {
                "step": s_step,
                "seen_images": s_seen,
                "rf_loss": avg_rf,
                "repa_loss": avg_repa if s_repa_count > 0 else None,
                "total_loss": avg_total,
                "gnorm_muon": gn_muon,
                "gnorm_adamw": gn_adamw,
                "lr_muon": float(meta["lr_muon"]),
                "lr_adamw": float(meta["lr_adamw"]),
                "mask_ratio": float(meta["mask_ratio"]),
                "lambda_repa": float(meta["lambda_repa"]),
                "bucket_hw": list(s_hw),
                "img_s": s_imgs / dt_safe,
                "vram_gb": vram_gb,
                "peak_vram_gb": peak_gb,
            }
            if first_step_rec is None:
                first_step_rec = rec
            last_step_rec = rec
            max_peak_vram_gb = max(max_peak_vram_gb, peak_gb)

            repa_str = f"{avg_repa:.4f}" if s_repa_count > 0 else "n/a"
            logger.info(
                "step=%d seen=%d | total=%.4f rf=%.4f repa=%s | gn_m=%.3f gn_a=%.3f | "
                "lr_m=%.2e lr_a=%.2e | mask=%.2f repa_w=%.2f | %dx%d | %.1f img/s | "
                "vram=%.2fG peak=%.2fG",
                s_step,
                s_seen,
                avg_total,
                avg_rf,
                repa_str,
                gn_muon,
                gn_adamw,
                rec["lr_muon"],
                rec["lr_adamw"],
                rec["mask_ratio"],
                rec["lambda_repa"],
                s_hw[0],
                s_hw[1],
                rec["img_s"],
                vram_gb,
                peak_gb,
            )

        def _flush_pending_log() -> None:
            nonlocal pending_log
            if pending_log is None:
                return
            meta = pending_log
            pending_log = None
            slot = int(meta["slot"])
            metrics_events[slot].synchronize()
            vals = metrics_pinned[slot].tolist()
            dt = float(step_start_evs[slot].elapsed_time(step_end_evs[slot])) / 1000.0
            _emit_log_record(
                meta,
                sum_rf=vals[0],
                sum_repa=vals[1],
                sum_total=vals[2],
                gn_muon=vals[3],
                gn_adamw=vals[4],
                dt=dt,
                vram_gb=float(meta["vram_gb"]),
                peak_gb=float(meta["peak_vram_gb"]),
            )

        # Graceful SIGINT / SIGTERM handling (1st aborts accum cleanly & saves; 2nd exits).
        stop_requested = False
        saving_checkpoint = False
        interrupt_count = 0
        interrupt_logged = False
        pending_interrupt_during_save: int | None = None

        def _log_interrupt_once() -> None:
            nonlocal interrupt_logged, pending_interrupt_during_save
            if interrupt_logged:
                return
            interrupt_logged = True
            if pending_interrupt_during_save is not None:
                sig = pending_interrupt_during_save
                pending_interrupt_during_save = None
                logger.warning(
                    "Interrupt received (sig=%d) during active checkpoint write — "
                    "finishing atomic os.replace before exiting...",
                    sig,
                )
            else:
                logger.warning(
                    "Interrupt received — aborting current accumulation and saving checkpoint..."
                )

        def _handle_signal(signum: int, _frame: Any) -> None:
            nonlocal stop_requested, interrupt_count, pending_interrupt_during_save
            interrupt_count += 1
            if interrupt_count >= 2:
                raise KeyboardInterrupt
            stop_requested = True
            stop_event.set()
            if saving_checkpoint:
                pending_interrupt_during_save = signum

        def _save_and_log_checkpoint(reason: str, trigger_cloud: bool = False) -> None:
            nonlocal last_saved_step, last_save_t, last_backup_t, saving_checkpoint
            assert ema is not None
            t_save_0 = time.perf_counter()
            saving_checkpoint = True
            try:
                full_p, ema_p = save_training_checkpoint(
                    ckpt_dir,
                    raw_model,
                    optimizer,
                    ema,
                    wsd,
                    step=step,
                    seen_images=seen_images,
                    config=cfg,
                    keep_last_k=keep_last_k,
                    cloud_backup=cloud_backup if cloud_enabled else None,
                )
            finally:
                saving_checkpoint = False
            if stop_requested:
                _log_interrupt_once()
            save_elapsed = time.perf_counter() - t_save_0
            last_saved_step = step
            last_save_t = time.monotonic()
            logger.info(
                "Checkpoint saved (%s): path=%s step=%d seen=%d elapsed=%.2fs",
                reason,
                full_p.resolve(),
                step,
                seen_images,
                save_elapsed,
            )
            if trigger_cloud and cloud_enabled and cloud_backup is not None:
                t_cloud = time.perf_counter()
                cloud_backup.submit(full_p, f"checkpoints/{full_p.name}")
                if ema_p is not None:
                    cloud_backup.submit(ema_p, f"checkpoints/{ema_p.name}")
                last_backup_t = time.monotonic()
                logger.info(
                    "Cloud backup queued: path=%s step=%d seen=%d elapsed=%.2fs",
                    full_p.resolve(),
                    step,
                    seen_images,
                    time.perf_counter() - t_cloud,
                )

        if in_main_thread:
            prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        raw_model.train()
        optimizer.zero_grad(set_to_none=True)

        use_h2d_prefetch = device.type == "cuda" and grad_accum > 1
        prefetch_stream: Any | None = torch.cuda.Stream(device=device) if use_h2d_prefetch else None
        prefetch_ready_ev: Any | None = torch.cuda.Event() if use_h2d_prefetch else None

        def _fetch_next_gpu_batch_on_prefetch_stream() -> dict[str, Any] | None:
            nonlocal aborted_accum
            if stop_requested:
                aborted_accum = True
                return None
            try:
                raw_b = next(data_iter)
            except StopIteration:
                if stop_requested:
                    aborted_accum = True
                    return None
                raise
            if stop_requested:
                aborted_accum = True
                return None
            assert prefetch_stream is not None and prefetch_ready_ev is not None
            with torch.cuda.stream(prefetch_stream):
                gpu_b = dequantize_batch_on_gpu(raw_b, device=device, dtype=torch.bfloat16)
                prefetch_ready_ev.record(prefetch_stream)
            return gpu_b

        while True:
            if stop_requested or (max_steps > 0 and step >= max_steps):
                if stop_requested:
                    _log_interrupt_once()
                break

            t_step_0 = time.perf_counter()
            cur_step = step + 1
            should_log = (
                cur_step == 1
                or cur_step % log_every == 0
                or (max_steps > 0 and cur_step == max_steps)
            )
            cur_slot = next_metric_slot
            if use_async_metrics and should_log:
                step_start_evs[cur_slot].record(torch.cuda.current_stream(device))
            cur_mask_ratio = mask_sched.value(step)
            cur_repa_w = repa_sched.value(step)

            sum_rf_t = torch.zeros((), device=device, dtype=torch.float32)
            sum_repa_t = torch.zeros((), device=device, dtype=torch.float32)
            sum_total_t = torch.zeros((), device=device, dtype=torch.float32)
            repa_count = 0
            imgs_this_step = 0
            last_hw: tuple[int, int] = (resolution, resolution)
            aborted_accum = False
            flush_after_micro = min(4, max(0, grad_accum - 1))

            prefetched_batch: dict[str, Any] | None = None
            if use_h2d_prefetch:
                prefetched_batch = _fetch_next_gpu_batch_on_prefetch_stream()

            raw_model.begin_grad_accum_step()

            for _micro in range(grad_accum):
                if aborted_accum or stop_requested:
                    aborted_accum = True
                    break
                if use_h2d_prefetch:
                    assert prefetched_batch is not None and prefetch_ready_ev is not None
                    main_stream = torch.cuda.current_stream(device)
                    main_stream.wait_event(prefetch_ready_ev)
                    batch = prefetched_batch
                    prefetched_batch = None
                    for key in ("latent", "dino", "text_emb", "text_mask"):
                        t_val = batch.get(key)
                        if isinstance(t_val, torch.Tensor):
                            t_val.record_stream(main_stream)
                    if _micro + 1 < grad_accum and not stop_requested:
                        prefetched_batch = _fetch_next_gpu_batch_on_prefetch_stream()
                        if aborted_accum or stop_requested:
                            aborted_accum = True
                            break
                else:
                    try:
                        raw_batch = next(data_iter)
                    except StopIteration:
                        if stop_requested:
                            aborted_accum = True
                            break
                        raise
                    if stop_requested:
                        aborted_accum = True
                        break
                    batch = dequantize_batch_on_gpu(raw_batch, device=device, dtype=torch.bfloat16)

                x0 = batch["latent"]
                dino = batch["dino"]
                txt = batch["text_emb"]
                txt_mask = batch["text_mask"]
                has_dino = bool(batch["has_dino"]) and dino is not None
                last_hw = batch["bucket_hw"]

                bs = int(x0.shape[0])
                imgs_this_step += bs

                # 10% CFG dropout using precomputed empty-string embedding
                txt, txt_mask = _apply_cfg_dropout(txt, txt_mask, null_emb_gpu, cfg_dropout)

                # Stratified Logit-Normal t + resolution-dependent shift alpha
                t = sample_stratified_logit_normal_t(bs, shift_alpha=shift_alpha, device=device)
                eps = torch.randn_like(x0)
                t_b = t.view(bs, 1, 1, 1)
                x0_f = x0.float()
                diff = eps.float() - x0_f
                v_target = diff.to(torch.bfloat16)
                x_t = (x0_f + t_b * diff).to(torch.bfloat16)
                del x0_f, diff

                run_repa = has_dino and model_cfg.enable_repa and cur_repa_w > 0.0
                out = model(
                    x_t,
                    t,
                    txt,
                    txt_mask,
                    mask_ratio=cur_mask_ratio,
                    run_repa=run_repa,
                )

                rf_loss = compute_weighted_rf_loss(
                    out.v_pred,
                    v_target,
                    out.vis_mask_32,
                    mask_loss_weight=mask_loss_weight,
                )
                if run_repa and out.repa_pred is not None and dino is not None:
                    repa_loss = compute_masked_repa_loss(out.repa_pred, dino, out.visible_indices)
                    total_loss = rf_loss + cur_repa_w * repa_loss
                    sum_repa_t.add_(repa_loss.detach())
                    repa_count += 1
                else:
                    total_loss = rf_loss

                (total_loss / float(grad_accum)).backward()
                if _micro == 0:
                    raw_model.mark_first_micro_done()

                sum_rf_t.add_(rf_loss.detach())
                sum_total_t.add_(total_loss.detach())

                if pending_log is not None and _micro == flush_after_micro:
                    # Flush previous step's deferred log after micro-batches are queued on GPU.
                    _flush_pending_log()

                if stop_requested:
                    aborted_accum = True
                    break

            if aborted_accum:
                _log_interrupt_once()
                # Never step optimizer on partial gradients after an interrupt.
                optimizer.zero_grad(set_to_none=True)
                raw_model.clear_direct_grad_refs()
                break

            gn_muon_t, gn_adamw_t = optimizer.clip_grad_norm_tensors()
            lr_scale = wsd.lr_scale(step)
            lr_muon, lr_adamw = optimizer.set_lr_scale(lr_scale)
            ema.wait_for_copy()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            raw_model.clear_direct_grad_refs()
            if n_fp8 > 0:
                raw_model.refresh_fp8_weights()

            step = cur_step
            seen_images += imgs_this_step
            ema.maybe_update(raw_model, step)

            if should_log:
                vram_gb = (
                    float(torch.cuda.memory_allocated(device) / (1024**3))
                    if device.type == "cuda"
                    else 0.0
                )
                peak_gb = (
                    float(torch.cuda.max_memory_allocated(device) / (1024**3))
                    if device.type == "cuda"
                    else 0.0
                )
                log_meta = {
                    "step": step,
                    "seen_images": seen_images,
                    "repa_count": repa_count,
                    "imgs_this_step": imgs_this_step,
                    "last_hw": last_hw,
                    "lr_muon": lr_muon,
                    "lr_adamw": lr_adamw,
                    "mask_ratio": cur_mask_ratio,
                    "lambda_repa": cur_repa_w,
                    "vram_gb": vram_gb,
                    "peak_vram_gb": peak_gb,
                }
                if use_async_metrics:
                    step_end_evs[cur_slot].record(torch.cuda.current_stream(device))
                    if pending_log is not None:
                        _flush_pending_log()
                    packed_metrics = torch.stack(
                        [sum_rf_t, sum_repa_t, sum_total_t, gn_muon_t, gn_adamw_t]
                    )
                    metrics_pinned[cur_slot].copy_(packed_metrics, non_blocking=True)
                    metrics_events[cur_slot].record(torch.cuda.current_stream(device))
                    log_meta["slot"] = cur_slot
                    pending_log = log_meta
                    next_metric_slot ^= 1
                else:
                    dt = max(1e-6, time.perf_counter() - t_step_0)
                    _emit_log_record(
                        log_meta,
                        sum_rf=float(sum_rf_t.item()),
                        sum_repa=float(sum_repa_t.item()),
                        sum_total=float(sum_total_t.item()),
                        gn_muon=float(gn_muon_t.item()),
                        gn_adamw=float(gn_adamw_t.item()),
                        dt=dt,
                        vram_gb=vram_gb,
                        peak_gb=peak_gb,
                    )

            now = time.monotonic()

            # Trigger validation render (on schedule or explicit --val-at-step for smoke test)
            do_val = (
                not stop_requested
                and not args.skip_val
                and (
                    (args.val_at_step is not None and step == int(args.val_at_step))
                    or (val_every_steps > 0 and step % val_every_steps == 0)
                    or (val_every_sec > 0 and (now - last_val_t) >= val_every_sec)
                )
            )
            if do_val:
                _flush_pending_log()
                val_res = run_validation_step(
                    raw_model,
                    optimizer,
                    ema,
                    step=step,
                    output_dir=val_output_dir,
                    val_prompts_path=val_prompts_path,
                    null_emb_path=null_emb_path,
                    manifest_path=val_cfg.get(
                        "manifest_path", "pipeline_state/models_manifest.json"
                    ),
                    resolution=resolution,
                    shift_alpha=shift_alpha,
                    cfg_scale=val_cfg_scale,
                    nfe_steps=val_steps_nfe,
                    seed=int(val_cfg.get("seed", 1234)),
                    max_prompts=val_max_prompts,
                    device=device,
                    decode_vae=True,
                    cloud_backup=cloud_backup if cloud_enabled else None,
                )
                val_results.append(val_res)
                last_val_t = time.monotonic()
                logger.info("Validation done: %s", json.dumps(val_res))

            # Periodic atomic checkpoint save (step cadence OR timer, whichever arrives first)
            due_step = save_every_steps > 0 and step % save_every_steps == 0
            due_timer = save_every_sec > 0 and (now - last_save_t) >= save_every_sec
            if not args.no_save and (due_step or due_timer):
                _flush_pending_log()
                reason = (
                    "step+timer" if (due_step and due_timer) else ("step" if due_step else "timer")
                )
                trigger_cloud = cloud_enabled and (now - last_backup_t) >= backup_every_sec
                _save_and_log_checkpoint(reason, trigger_cloud=trigger_cloud)

            if stop_requested:
                _log_interrupt_once()
                break

        _flush_pending_log()
        if stop_requested and not args.no_save and step > last_saved_step:
            _save_and_log_checkpoint("interrupt", trigger_cloud=False)
    finally:
        primary_exc = sys.exc_info()[0] is not None
        stop_event.set()
        if in_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if dataset is not None:
            try:
                dataset.close()
            except Exception as exc:
                logger.warning("Error closing dataset during teardown: %s", exc)
        ema_close_exc: BaseException | None = None
        if ema is not None:
            try:
                ema.close()
            except BaseException as exc:
                ema_close_exc = exc
        if cloud_backup is not None:
            try:
                cloud_backup.close()
            except Exception as exc:
                logger.warning("Error closing cloud_backup during teardown: %s", exc)
        if ema_close_exc is not None and not primary_exc:
            raise ema_close_exc

    if device.type == "cuda":
        max_peak_vram_gb = max(
            max_peak_vram_gb, float(torch.cuda.max_memory_allocated(device) / (1024**3))
        )

    return {
        "steps_completed": step,
        "seen_images": seen_images,
        "last_saved_step": last_saved_step,
        "interrupted": stop_requested,
        "first_step": first_step_rec,
        "last_step": last_step_rec,
        "max_peak_vram_gb": max_peak_vram_gb,
        "val_results": val_results,
        "adamw_backend": optimizer.adamw_backend,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `scripts/train_udit.py`."""
    p = argparse.ArgumentParser(description="8GB VRAM Trainer for U-DiT-0.4B (Single-Stream)")
    p.add_argument("--config", type=Path, required=True, help="Stage YAML config path.")
    p.add_argument("--pipeline-config", type=Path, default=Path("config.yaml"))
    p.add_argument(
        "--source",
        choices=("lan", "local_tar", "gdrive_api", "synthetic"),
        default=None,
    )
    p.add_argument("--lan-url", default=None, help="LAN RAM server URL (e.g. http://IP:8080).")
    p.add_argument("--local-tar-dir", type=Path, default=None)
    p.add_argument("--remote", default=None)
    p.add_argument("--res", type=int, choices=(512, 1024), default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--mask-ratio", type=float, default=None)
    p.add_argument(
        "--grad-checkpointing",
        choices=("full", "dit_only", "conv_only", "conv_half", "none"),
        default=None,
    )
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--decay-steps", type=int, default=None, help="Trigger WSD linear decay now.")
    p.add_argument("--resume", default=None, help="Path to checkpoint or 'auto'.")
    p.add_argument("--init-from", type=Path, default=None, help="Load model+EMA weights only.")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--val-dir", type=Path, default=None)
    p.add_argument("--null-emb", type=Path, default=None)
    p.add_argument("--val-at-step", type=int, default=None)
    p.add_argument("--val-max-prompts", type=int, default=None)
    p.add_argument("--val-nfe", type=int, default=None)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--no-cloud", action="store_true")
    p.add_argument("--compile", dest="compile", action="store_true", default=None)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--fp8-linear", dest="fp8_linear", action="store_true", default=None)
    p.add_argument("--no-fp8-linear", dest="fp8_linear", action="store_false")
    p.add_argument("--synthetic-hw", default=None, help="Override synthetic HxW (e.g. 512x512).")
    p.add_argument("--synthetic-no-dino", action="store_true")
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--summary-json", type=Path, default=None)
    return p


def main() -> int:
    """CLI entrypoint for `scripts/train_udit.py`."""
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = _load_yaml_config(args.config)
    summary = train(cfg, args)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training finished: %s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
