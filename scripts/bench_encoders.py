#!/usr/bin/env python3
"""Offline micro-benchmark of `UnifiedFP8Encoder` (no HF streaming, no Drive upload).

Run it on the target GPU (e.g. Colab A100) after `setup_models.py` and `fit_pca.py` to see
where one batch spends its time and whether the GPU is device-bound or host-bound:

    python scripts/bench_encoders.py --config config_colab_a100_10m.yaml --profile

Compare variants by re-running with `--qwen-mode eager|default|reduce-overhead` and
`--dino-mode default|reduce-overhead` (each run reloads the models and recompiles).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.encoders import UnifiedFP8Encoder  # noqa: E402
from fp8_pipeline.models import ModelsManifest  # noqa: E402
from fp8_pipeline.pca import require_dino_pca  # noqa: E402

_TAGS = (
    "general, 1girl, solo, long hair, blue eyes, looking at viewer, smile, school uniform, "
    "outdoors, cherry blossoms, standing, skirt, ribbon, hair ornament, day, blue sky, "
    "cloud, petals, wind, from side, upper body, open mouth, bangs, 2024, masterpiece"
)


def _parse_shapes(text: str) -> list[tuple[int, int]]:
    shapes: list[tuple[int, int]] = []
    for part in text.split(","):
        h_str, w_str = part.lower().split("x")
        shapes.append((int(h_str), int(w_str)))
    return shapes


def main() -> int:
    """Benchmark encoder stages per bucket shape and optionally profile one warm batch."""
    parser = argparse.ArgumentParser(description="Micro-benchmark UnifiedFP8Encoder stages.")
    parser.add_argument("--config", type=Path, default=Path("config_colab_a100_10m.yaml"))
    parser.add_argument("--shapes", default="448x608,512x512", help="HxW list, comma separated.")
    parser.add_argument("--iters", type=int, default=8, help="Timed iterations per shape.")
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override batch size for all shapes."
    )
    parser.add_argument("--dino-mode", choices=("default", "reduce-overhead"), default=None)
    parser.add_argument(
        "--qwen-mode", choices=("default", "reduce-overhead", "eager"), default=None
    )
    parser.add_argument("--profile", action="store_true", help="Profile one warm batch.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    if args.batch_size is not None:
        cfg.runtime.batch_size_512 = int(args.batch_size)
        cfg.runtime.batch_size_1024 = int(args.batch_size)
    if args.dino_mode is not None:
        cfg.runtime.dino_compile_mode = args.dino_mode
    if args.qwen_mode == "eager":
        cfg.runtime.compile_qwen = False
    elif args.qwen_mode is not None:
        cfg.runtime.compile_qwen = True
        cfg.runtime.qwen_compile_mode = args.qwen_mode

    manifest = ModelsManifest.load(cfg.models_manifest_path)
    pca = require_dino_pca(cfg.pca_path)
    enc = UnifiedFP8Encoder(manifest=manifest, pca=pca, cfg=cfg, device="cuda")
    try:
        tok = enc.clone_tokenizer()
        is_cuda = enc.device == "cuda" and torch.cuda.is_available()
        pre_cache: dict[tuple[int, int], tuple[list[str], dict[str, torch.Tensor]]] = {}
        rng = np.random.default_rng(0)

        for h, w in _parse_shapes(args.shapes):
            tier = 1024 if max(h, w) > 768 else 512
            bs = (
                int(args.batch_size)
                if args.batch_size is not None
                else enc.effective_batch_size(tier)
            )
            max_len = 128 if tier == 1024 else 64
            cache_key = (bs, max_len)
            if cache_key not in pre_cache:
                prompts = [_TAGS] * bs
                pre = tok(
                    prompts,
                    max_length=max_len,
                    padding="max_length",
                    truncation=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )
                pre_cache[cache_key] = (prompts, pre)
            prompts, pre = pre_cache[cache_key]

            rgb = rng.integers(0, 256, size=(bs, h, w, 3), dtype=np.uint8)
            pinned: torch.Tensor | None = None
            if is_cuda:
                pinned = torch.empty((bs, h, w, 3), dtype=torch.uint8, pin_memory=True)
                pinned.numpy()[:] = rgb

            def run(
                _rgb: np.ndarray = rgb,
                _pinned: torch.Tensor | None = pinned,
                _prompts: list[str] = prompts,
                _tier: int = tier,
                _max_len: int = max_len,
                _pre: dict[str, torch.Tensor] = pre,
            ) -> None:
                enc.encode_batch(
                    rgb_batch_u8=_rgb,
                    prompts=_prompts,
                    resolution_tier=_tier,
                    max_text_len=_max_len,
                    pinned_rgb_tensor=_pinned,
                    pretokenized=_pre,
                )

            print(f"\n=== shape {h}x{w} (tier={tier}px, max_len={max_len}), bs={bs} ===")
            # Per-stage timings (forces device syncs). Hit 1 compiles, hit 2 captures.
            for i in range(args.iters):
                enc._timing_batches_logged = 0
                t0 = time.perf_counter()
                run()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                t = enc.last_batch_timing_ms or {}
                print(
                    f"  iter {i + 1:2d}: wall={wall_ms:8.1f} ms | vae={t.get('vae_ms', 0):7.1f} "
                    f"dino={t.get('dino_ms', 0):7.1f} qwen={t.get('qwen_ms', 0):7.1f} "
                    f"quant={t.get('quant_ms', 0):6.1f}"
                )

            # Pure throughput without any extra stage syncs (what the pipeline really sees).
            enc._timing_batches_logged = 1
            enc._warm_timing_logged = 99
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                run()
            if is_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(
                f"  steady-state: {dt * 1000.0 / args.iters:.1f} ms/batch -> "
                f"{bs * args.iters / dt:.1f} img/s"
            )

            if args.profile:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if is_cuda:
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                with torch.profiler.profile(activities=activities) as prof:
                    run()
                    if is_cuda:
                        torch.cuda.synchronize()
                avg = prof.key_averages()
                if is_cuda:
                    print("\n  --- top ops by CUDA time ---")
                    print(
                        avg.table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=60)
                    )
                print("\n  --- top ops by self CPU time (host stalls: syncs, memcpy, launches) ---")
                print(
                    avg.table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=60)
                )

        print(f"\npeak VRAM: {enc.peak_vram_gb():.2f} GB")
    finally:
        enc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
