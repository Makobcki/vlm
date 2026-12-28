"""Stage 1-4 + v1.1 Looped-DiT training pipeline orchestrator for U-DiT-0.4B.

Enforces RFC Section 6 engineering invariants before launching native CUDA 13.4 runs:
  - Invariant #1: Blocks excessive Stage 1 (256px) warmup steps so 7x7 depthwise stack
    at 16x16 does not hijack global composition from the 64-token DiT core.
  - Invariant #5: Requires explicit confirmation of FLUX.2-klein-4B Apache-2.0 license
    before launching Stage 3 teacher distillation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def validate_stage_invariants(cfg: dict[str, Any], requested_steps: int) -> None:
    """Validate RFC Section 6 guardrails for a stage configuration.

    Raises:
        ValueError: If Stage 1 warmup exceeds max_warmup_steps or Stage 3 lacks license flag.
    """
    stage = int(cfg.get("stage", 1))
    if stage == 1:
        max_steps = int(cfg.get("max_warmup_steps", cfg.get("stage1_max_warmup_steps", 15000)))
        if requested_steps > max_steps:
            raise ValueError(
                f"Stage 1 (256px) requested {requested_steps} steps > max_warmup_steps={max_steps} "
                "(RFC Invariant #1: do not overtrain Stage 1 at 256px)."
            )
    if stage == 3 and not bool(cfg.get("teacher_license_confirmed", False)):
        raise ValueError(
            "Stage 3 distillation requires teacher_license_confirmed=true "
            "(RFC Invariant #5: confirm FLUX.2-klein-4B Apache-2.0 commercial eligibility)."
        )


def build_train_command(
    train_bin: Path,
    config_path: Path,
    steps: int,
    batch_size: int,
    shard_path: Path | None = None,
    load_ckpt: Path | None = None,
    save_ckpt: Path | None = None,
    precision: str | None = None,
    ema_cpu: bool = False,
    overfit_samples: int = 0,
    grad_ckpt: bool = False,
    log_every: int = 10,
    save_raw: bool = False,
    grad_ckpt_conv: bool = False,
    grad_accum: int = 1,
    ema_every: int = 1,
    shuffle: bool = False,
    save_every: int = 0,
) -> list[str]:
    """Assemble command line for the native CUDA 13.4 udit_train executable."""
    cmd = [
        str(train_bin),
        "--config",
        str(config_path),
        "--steps",
        str(steps),
        "--batch",
        str(batch_size),
    ]
    if shard_path is not None:
        cmd += ["--shard", str(shard_path)]
    else:
        cmd += ["--synthetic"]
    if load_ckpt is not None:
        cmd += ["--load", str(load_ckpt)]
    if save_ckpt is not None:
        cmd += ["--save", str(save_ckpt)]
    if precision is not None:
        cmd += ["--precision", precision]
    if ema_cpu:
        cmd += ["--ema-cpu"]
    if overfit_samples > 0:
        cmd += ["--overfit-samples", str(overfit_samples)]
    if grad_ckpt:
        cmd += ["--grad-ckpt"]
    if grad_ckpt_conv:
        cmd += ["--grad-ckpt-conv"]
    if grad_accum > 1:
        cmd += ["--grad-accum", str(grad_accum)]
    if ema_every > 1:
        cmd += ["--ema-every", str(ema_every)]
    if shuffle:
        cmd += ["--shuffle"]
    if save_every > 0:
        cmd += ["--save-every", str(save_every)]
    if log_every >= 1:
        cmd += ["--log-every", str(log_every)]
    if save_raw:
        cmd += ["--save-raw"]
    return cmd


def run_training_stage(
    config_path: Path,
    steps: int,
    batch_size: int,
    shard_path: Path | None = None,
    load_ckpt: Path | None = None,
    save_ckpt: Path | None = None,
    precision: str | None = None,
    ema_cpu: bool = False,
    overfit_samples: int = 0,
    grad_ckpt: bool = False,
    grad_ckpt_conv: bool = False,
    grad_accum: int = 1,
    ema_every: int = 1,
    shuffle: bool = False,
    save_every: int = 0,
    log_every: int = 10,
    save_raw: bool = False,
    dry_run: bool = False,
    train_bin: Path | None = None,
) -> int:
    """Validate stage invariants and invoke the native CUDA udit_train binary."""
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if ema_every < 1:
        raise ValueError(f"ema_every must be >= 1, got {ema_every}")
    if overfit_samples < 0:
        raise ValueError(f"overfit_samples must be >= 0, got {overfit_samples}")
    if save_every < 0:
        raise ValueError(f"save_every must be >= 0, got {save_every}")
    if log_every < 0:
        raise ValueError(f"log_every must be >= 0, got {log_every}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate_stage_invariants(cfg, steps)

    if train_bin is None:
        root = Path(__file__).resolve().parent.parent
        train_bin = root / "build" / "udit_train"

    cmd = build_train_command(
        train_bin=train_bin,
        config_path=config_path,
        steps=steps,
        batch_size=batch_size,
        shard_path=shard_path,
        load_ckpt=load_ckpt,
        save_ckpt=save_ckpt,
        precision=precision,
        ema_cpu=ema_cpu,
        overfit_samples=overfit_samples,
        grad_ckpt=grad_ckpt,
        log_every=log_every,
        save_raw=save_raw,
        grad_ckpt_conv=grad_ckpt_conv,
        grad_accum=grad_accum,
        ema_every=ema_every,
        shuffle=shuffle,
        save_every=save_every,
    )

    if dry_run:
        print("DRY RUN:", " ".join(cmd))
        return 0

    if not train_bin.exists():
        raise FileNotFoundError(f"Native trainer binary missing: {train_bin}. Build with CMake.")

    res = subprocess.run(cmd, check=False)
    return res.returncode


def main() -> int:
    """CLI entry point for orchestrating U-DiT-0.4B training stages."""
    parser = argparse.ArgumentParser(description="Run U-DiT-0.4B CUDA 13.4 training stage")
    parser.add_argument("--config", type=Path, required=True, help="Stage JSON config path")
    parser.add_argument("--shard", type=Path, default=None, help="Pre-cached .uditshard file")
    parser.add_argument("--steps", type=int, default=10, help="Number of optimizer steps")
    parser.add_argument("--batch", type=int, default=1, help="Batch size")
    parser.add_argument("--load", type=Path, default=None, help="Initial .udit checkpoint")
    parser.add_argument("--save", type=Path, default=None, help="Output .udit checkpoint")
    parser.add_argument("--precision", choices=["bf16", "fp8", "mxfp8"], default=None)
    parser.add_argument("--ema-cpu", action="store_true", help="Offload EMA to CPU RAM")
    parser.add_argument(
        "--overfit-samples", type=int, default=0, help="Restrict shard to first K samples"
    )
    parser.add_argument(
        "--grad-ckpt", action="store_true", help="Enable DiT gradient checkpointing"
    )
    parser.add_argument(
        "--grad-ckpt-conv",
        action="store_true",
        help="Enable ConvNeXt encoder/decoder gradient checkpointing",
    )
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps"
    )
    parser.add_argument(
        "--ema-every", type=int, default=1, help="Update EMA shadow weights every N steps"
    )
    parser.add_argument(
        "--shuffle", action="store_true", help="Enable deterministic epoch-level shard shuffling"
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Save periodic checkpoints every N steps (0 disables)",
    )
    parser.add_argument("--log-every", type=int, default=10, help="Log interval in steps")
    parser.add_argument(
        "--save-raw", action="store_true", help="Save live non-EMA weights to checkpoint"
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate invariants and print cmd")
    args = parser.parse_args()

    return run_training_stage(
        config_path=args.config,
        steps=args.steps,
        batch_size=args.batch,
        shard_path=args.shard,
        load_ckpt=args.load,
        save_ckpt=args.save,
        precision=args.precision,
        ema_cpu=args.ema_cpu,
        overfit_samples=args.overfit_samples,
        grad_ckpt=args.grad_ckpt,
        grad_ckpt_conv=args.grad_ckpt_conv,
        grad_accum=args.grad_accum,
        ema_every=args.ema_every,
        shuffle=args.shuffle,
        save_every=args.save_every,
        log_every=args.log_every,
        save_raw=args.save_raw,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
