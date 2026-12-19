#!/usr/bin/env python3
"""One-time preparation of `null_text_emb.pt` and `val_prompts.pt` using Qwen3.5-0.8B.

Avoids loading `Qwen3.5-0.8B` during training:
  - `pipeline_state/null_text_emb.pt`: empty prompt `""` embedding for 10% CFG dropout & val uncond
  - `pipeline_state/val_prompts.pt`: 16 fixed validation prompts across anime/portraits/16:9/
    typography/photo scenes with `masterpiece, best quality` and negative `low quality`
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
from pathlib import Path
from typing import Any

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.models import ModelsManifest  # noqa: E402

logger = logging.getLogger(__name__)

# 16 fixed control prompts: anime scenes, 2:3 portraits, 16:9 landscapes, dual characters with
# colors, complex lighting, 3 typography prompts, and 2 photorealistic prompts.
VAL_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "anime_portrait_blue",
        "prompt": (
            "1girl, silver hair, blue eyes, white ribbon, serene smile, cherry blossoms, "
            "soft daylight, upper body portrait, masterpiece, best quality"
        ),
        "bucket_512": (640, 416),
        "bucket_1024": (1248, 832),
    },
    {
        "name": "anime_portrait_cyber",
        "prompt": (
            "1girl, short black bob hair, glowing amber visor, dark techwear jacket, "
            "rainy neon alley at night, shallow depth of field, masterpiece, best quality"
        ),
        "bucket_512": (640, 416),
        "bucket_1024": (1248, 832),
    },
    {
        "name": "anime_portrait_knight",
        "prompt": (
            "1boy, messy blonde hair, emerald eyes, ornate steel pauldrons, crimson cape, "
            "determined expression, sunset sky, masterpiece, best quality"
        ),
        "bucket_512": (640, 416),
        "bucket_1024": (1248, 832),
    },
    {
        "name": "anime_landscape_shrine",
        "prompt": (
            "scenery, mountain shinto shrine, vermilion torii gates, morning mist, "
            "autumn maple trees, golden sunbeams, wide shot, masterpiece, best quality"
        ),
        "bucket_512": (384, 672),
        "bucket_1024": (768, 1344),
    },
    {
        "name": "anime_landscape_coast",
        "prompt": (
            "scenery, seaside train station at twilight, reflective wet platform, "
            "cumulonimbus clouds over ocean, pastel pink sky, masterpiece, best quality"
        ),
        "bucket_512": (384, 672),
        "bucket_1024": (768, 1344),
    },
    {
        "name": "anime_landscape_library",
        "prompt": (
            "indoors, towering wooden fantasy library, arched stained glass windows, "
            "floating dust motes, warm candlelight, wide perspective, masterpiece, best quality"
        ),
        "bucket_512": (384, 672),
        "bucket_1024": (768, 1344),
    },
    {
        "name": "dual_chars_colors_1",
        "prompt": (
            "2girls, left girl with crimson twin tails and black dress, right girl with "
            "cobalt blue long hair and white uniform, standing back to back in sunlit courtyard, "
            "masterpiece, best quality"
        ),
        "bucket_512": (512, 512),
        "bucket_1024": (1024, 1024),
    },
    {
        "name": "dual_chars_colors_2",
        "prompt": (
            "1boy 1girl, boy wearing forest green scarf, girl holding yellow umbrella, "
            "crossing city street during evening drizzle, warm reflections, "
            "masterpiece, best quality"
        ),
        "bucket_512": (416, 640),
        "bucket_1024": (832, 1248),
    },
    {
        "name": "complex_lighting_backlit",
        "prompt": (
            "1girl, translucent lace dress, standing inside dark cathedral, dramatic volumetric "
            "god rays through rose window, rim lighting, floating petals, masterpiece, best quality"
        ),
        "bucket_512": (576, 448),
        "bucket_1024": (1152, 928),
    },
    {
        "name": "complex_lighting_lantern",
        "prompt": (
            "1girl, kimono with gold embroidery, holding glowing paper lantern by dark river, "
            "bioluminescent blue ripples, warm orange face glow, night, masterpiece, best quality"
        ),
        "bucket_512": (512, 512),
        "bucket_1024": (1024, 1024),
    },
    {
        "name": "anime_action_cafe",
        "prompt": (
            "1girl, barista apron, pouring latte art in cozy wooden cafe, sunlight through "
            "plants, cups and pastries on counter, detailed interior, masterpiece, best quality"
        ),
        "bucket_512": (448, 608),
        "bucket_1024": (896, 1184),
    },
    {
        "name": "text_neon_sign",
        "prompt": (
            "A rainy cyberpunk street at night with a bright pink neon sign clearly reading "
            '"OPEN 24H" above a noodle shop entrance, reflections on asphalt, '
            "masterpiece, best quality"
        ),
        "bucket_512": (512, 512),
        "bucket_1024": (1024, 1024),
    },
    {
        "name": "text_book_cover",
        "prompt": (
            "Clean minimalist graphic poster on cream paper featuring bold dark serif text "
            '"AUTUMN ECHOES" above a simple red maple leaf illustration, '
            "masterpiece, best quality"
        ),
        "bucket_512": (640, 416),
        "bucket_1024": (1248, 832),
    },
    {
        "name": "text_cafe_chalkboard",
        "prompt": (
            "Wooden A-frame chalkboard menu outside a sunny bakery with crisp white chalk text "
            '"FRESH COFFEE", potted lavender beside it, masterpiece, best quality'
        ),
        "bucket_512": (512, 512),
        "bucket_1024": (1024, 1024),
    },
    {
        "name": "photo_street_tokyo",
        "prompt": (
            "Candid 35mm photograph of a quiet Tokyo side street after rain, glowing vending "
            "machine, wet cobblestones, natural film grain, realistic lighting, "
            "masterpiece, best quality"
        ),
        "bucket_512": (416, 640),
        "bucket_1024": (832, 1248),
    },
    {
        "name": "photo_still_life_ceramic",
        "prompt": (
            "Editorial studio photograph of a matte ceramic teapot and two matcha cups on raw "
            "linen cloth, soft diffused window light, natural shadows, crisp focus, "
            "masterpiece, best quality"
        ),
        "bucket_512": (512, 512),
        "bucket_1024": (1024, 1024),
    },
]

NEGATIVE_PROMPT = "low quality"


def _atomic_save(obj: Any, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, dst_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _encode_single(
    text: str,
    lm: Any,
    tokenizer: Any,
    hidden_idx: int,
    max_length: int,
    device: str,
) -> torch.Tensor:
    toks = tokenizer(
        [text],
        max_length=max_length,
        padding=False,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    input_ids = toks["input_ids"]
    attn_mask = toks["attention_mask"]
    if input_ids.shape[1] == 0:
        fallback_id = tokenizer.eos_token_id
        if fallback_id is None:
            fallback_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        input_ids = torch.tensor([[int(fallback_id)]], dtype=torch.long)
        attn_mask = torch.tensor([[1]], dtype=torch.long)

    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)
    with torch.inference_mode():
        out = lm(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states[hidden_idx][0]  # [L_real, D]
        valid = attn_mask[0].bool()
        real_hs = hs[valid].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return real_hs


def prepare_assets(
    pipeline_config_path: Path,
    out_dir: Path,
    device: str = "cuda",
    max_length: int = 128,
) -> tuple[Path, Path]:
    """Encode and atomically persist `null_text_emb.pt` and `val_prompts.pt`."""
    from transformers import AutoModel, AutoTokenizer

    cfg = load_config(pipeline_config_path)
    manifest = ModelsManifest.load(cfg.models_manifest_path)
    hidden_idx = int(
        cfg.raw.get("models", {}).get("text_encoder", {}).get("hidden_state_index", -2)
    )
    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    logger.info("Loading Qwen3.5-0.8B from %s on %s...", manifest.text_encoder.local_dir, use_dev)
    tokenizer = AutoTokenizer.from_pretrained(manifest.text_encoder.local_dir)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    full_model = AutoModel.from_pretrained(
        manifest.text_encoder.local_dir,
        dtype=torch.bfloat16,
    ).eval()
    lm = getattr(full_model, "language_model", full_model)
    if lm is not full_model:
        del full_model
        gc.collect()
    lm = lm.to(use_dev)

    try:
        null_emb = _encode_single("", lm, tokenizer, hidden_idx, max_length, use_dev)
        neg_emb = _encode_single(NEGATIVE_PROMPT, lm, tokenizer, hidden_idx, max_length, use_dev)

        encoded_prompts: list[dict[str, Any]] = []
        for entry in VAL_PROMPTS:
            emb = _encode_single(entry["prompt"], lm, tokenizer, hidden_idx, max_length, use_dev)
            encoded_prompts.append(
                {
                    "name": entry["name"],
                    "prompt": entry["prompt"],
                    "negative": NEGATIVE_PROMPT,
                    "text_emb": emb,
                    "neg_emb": neg_emb,
                    "bucket_512": tuple(entry["bucket_512"]),
                    "bucket_1024": tuple(entry["bucket_1024"]),
                }
            )
    finally:
        del lm
        gc.collect()
        if use_dev == "cuda":
            torch.cuda.empty_cache()

    null_path = out_dir / "null_text_emb.pt"
    val_path = out_dir / "val_prompts.pt"
    _atomic_save(
        {
            "emb": null_emb,
            "prompt": "",
            "hidden_index": hidden_idx,
            "model_repo": manifest.text_encoder.repo_id,
        },
        null_path,
    )
    _atomic_save(
        {
            "prompts": encoded_prompts,
            "null_text_emb": null_emb,
            "negative_prompt": NEGATIVE_PROMPT,
            "negative_emb": neg_emb,
            "hidden_index": hidden_idx,
            "model_repo": manifest.text_encoder.repo_id,
        },
        val_path,
    )
    logger.info(
        "Saved %s (shape=%s) and %s (%d prompts)",
        null_path,
        tuple(null_emb.shape),
        val_path,
        len(encoded_prompts),
    )
    return null_path, val_path


def main() -> int:
    """CLI entrypoint for `scripts/prepare_val_assets.py`."""
    parser = argparse.ArgumentParser(
        description="Precompute null_text_emb.pt and val_prompts.pt with Qwen3.5-0.8B."
    )
    parser.add_argument("--pipeline-config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("pipeline_state"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    prepare_assets(
        pipeline_config_path=args.pipeline_config,
        out_dir=args.out_dir,
        device=args.device,
        max_length=args.max_length,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
