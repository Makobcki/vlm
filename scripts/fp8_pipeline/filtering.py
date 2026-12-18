"""Uncensored technical filtering, per-year percentiles, and rare-tag pruning for booru data."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .bucketing import check_image_geometry
from .config import FilterConfig

# All booru ratings are explicitly permitted (ZERO censorship policy).
VALID_BOORU_RATINGS = frozenset(
    {"g", "s", "q", "e", "general", "sensitive", "questionable", "explicit"}
)


@dataclass
class BooruRecord:
    """Normalized metadata record from Danbooru2026 or Yandere2026 Parquet."""

    post_id: int
    source: str
    rating: str
    year: int
    score: int
    fav_count: int
    width: int
    height: int
    file_size: int
    tags_general: list[str] = field(default_factory=list)
    tags_character: list[str] = field(default_factory=list)
    tags_copyright: list[str] = field(default_factory=list)
    tags_artist: list[str] = field(default_factory=list)
    tags_meta: list[str] = field(default_factory=list)
    quality_tag: str = ""
    percentile: float = 0.5

    @property
    def all_tags(self) -> set[str]:
        """Return union of all tag categories for blacklist/background checks."""
        return (
            set(self.tags_general)
            | set(self.tags_character)
            | set(self.tags_copyright)
            | set(self.tags_artist)
            | set(self.tags_meta)
        )

    @property
    def ranking_metric(self) -> float:
        """Primary quality metric: prefer fav_count when present, else score."""
        return float(self.fav_count if self.fav_count > 0 else self.score)


def normalize_booru_rating(raw_rating: str | None, source: str = "danbooru2026") -> str:
    """Normalize short booru rating code to canonical full word WITHOUT filtering any rating.

    Policy: ALL ratings (g, s, q, e) are preserved and never filtered out.
    """
    code = (raw_rating or "").strip().lower()
    if code in ("g", "general"):
        return "general"
    if code in ("s", "sensitive", "safe"):
        # On Yande.re, 's' historically meant 'safe' (general); on Danbooru, 's' is 'sensitive'.
        return "general" if "yandere" in source.lower() and code == "s" else "sensitive"
    if code in ("q", "questionable"):
        return "questionable"
    if code in ("e", "explicit"):
        return "explicit"
    return "general"


def has_technical_trash(tags: set[str], blacklist: set[str]) -> bool:
    """Return True if any technical-trash tag from config.yaml is present."""
    return bool(tags.intersection(blacklist))


def is_simple_background(tags: set[str], simple_bg_tags: set[str]) -> bool:
    """Return True if the image has white/simple background tags."""
    return bool(tags.intersection(simple_bg_tags))


def assign_per_year_percentiles_and_quality(
    records: list[BooruRecord],
    filter_cfg: FilterConfig,
) -> list[BooruRecord]:
    """Compute within-year fav_count/score percentiles and assign quality tags.

    Rules:
      - Top 10% (percentile >= 0.90) -> "masterpiece"
      - 10%..35% (0.65 <= percentile < 0.90) -> "best quality"
      - Bottom 10% of tech-filter survivors (percentile <= 0.10) -> "low quality"
      - Remaining middle -> "" (no explicit quality tag)
    """
    by_year: dict[int, list[BooruRecord]] = defaultdict(list)
    for rec in records:
        by_year[rec.year].append(rec)

    for _year, group in by_year.items():
        group.sort(key=lambda r: (r.ranking_metric, r.post_id))
        n = len(group)
        denom = max(1, n - 1)
        for idx, rec in enumerate(group):
            pct = 1.0 if n == 1 else (idx / denom)
            rec.percentile = pct
            if pct >= filter_cfg.masterpiece_min:
                rec.quality_tag = "masterpiece"
            elif pct >= filter_cfg.best_quality_min:
                rec.quality_tag = "best quality"
            elif pct <= filter_cfg.low_quality_max:
                rec.quality_tag = "low quality"
            else:
                rec.quality_tag = ""
    return records


def prune_rare_artist_and_character_tags(
    records: list[BooruRecord],
    min_freq: int = 25,
) -> tuple[list[BooruRecord], dict[str, int]]:
    """Strip artist and character tags occurring fewer than `min_freq` times in the selection.

    Args:
        records: Filtered BooruRecord list.
        min_freq: Minimum occurrence frequency (default 25).

    Returns:
        Tuple of (updated records, summary stats dict).
    """
    artist_counts: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    for rec in records:
        artist_counts.update(rec.tags_artist)
        char_counts.update(rec.tags_character)

    keep_artists = {t for t, c in artist_counts.items() if c >= min_freq}
    keep_chars = {t for t, c in char_counts.items() if c >= min_freq}

    removed_artist_occ = 0
    removed_char_occ = 0
    for rec in records:
        orig_a = len(rec.tags_artist)
        orig_c = len(rec.tags_character)
        rec.tags_artist = [t for t in rec.tags_artist if t in keep_artists]
        rec.tags_character = [t for t in rec.tags_character if t in keep_chars]
        removed_artist_occ += orig_a - len(rec.tags_artist)
        removed_char_occ += orig_c - len(rec.tags_character)

    stats = {
        "unique_artists_kept": len(keep_artists),
        "unique_characters_kept": len(keep_chars),
        "removed_artist_occurrences": removed_artist_occ,
        "removed_character_occurrences": removed_char_occ,
    }
    return records, stats


def filter_booru_records(
    records: list[BooruRecord],
    filter_cfg: FilterConfig,
    min_short_side: int,
    priority_years: tuple[int, int] = (2018, 2026),
    min_percentile: float = 0.0,
    target_count: int | None = None,
    seed: int = 42,
) -> tuple[list[BooruRecord], dict[str, Any]]:
    """Apply uncensored technical filtering, per-year percentiles, simple-bg cap, and tag pruning.

    Guarantees:
      1. ZERO rating censorship: g, s, q, e are all kept.
      2. Technical trash tags from `filter_cfg.technical_blacklist` are excluded.
      3. Strict geometry check (no upscale, >= 25 KB, AR <= 2.5:1).
      4. Per-year fav_count/score percentile ranking and quality tag assignment.
      5. Priority years (e.g. 2018-2026 / 2020-2026) are prioritized up to target_count.
      6. Simple/white background samples capped at <= `filter_cfg.max_simple_bg_ratio` (12%).
      7. Artist & character tags with frequency < `min_artist_character_freq` (25) are pruned.
    """
    blacklist = {t.strip().lower() for t in filter_cfg.technical_blacklist}
    simple_bg_set = {t.strip().lower() for t in filter_cfg.simple_bg_tags}

    survivors: list[BooruRecord] = []
    rejected_reasons: Counter[str] = Counter()

    for rec in records:
        geo = check_image_geometry(
            width=rec.width,
            height=rec.height,
            file_bytes=rec.file_size,
            min_short_side=min_short_side,
            min_file_bytes=filter_cfg.min_file_bytes,
            max_aspect_ratio=filter_cfg.max_aspect_ratio,
        )
        if not geo.ok:
            rejected_reasons[geo.reason] += 1
            continue

        tags_lower = {t.lower() for t in rec.all_tags}
        if has_technical_trash(tags_lower, blacklist):
            rejected_reasons["technical_blacklist"] += 1
            continue

        survivors.append(rec)

    # Assign per-year percentiles & quality tags across all tech-clean survivors
    assign_per_year_percentiles_and_quality(survivors, filter_cfg)

    if min_percentile > 0.0:
        survivors = [r for r in survivors if r.percentile >= min_percentile]

    # Separate into simple-background vs rich-background, prioritizing priority_years & percentile
    y_min, y_max = priority_years

    def _sort_key(r: BooruRecord) -> tuple[int, float, int]:
        in_priority = 1 if (y_min <= r.year <= y_max) else 0
        return (in_priority, r.percentile, r.post_id)

    rich_bg: list[BooruRecord] = []
    simple_bg: list[BooruRecord] = []
    for rec in survivors:
        if is_simple_background({t.lower() for t in rec.all_tags}, simple_bg_set):
            simple_bg.append(rec)
        else:
            rich_bg.append(rec)

    rich_bg.sort(key=_sort_key, reverse=True)
    simple_bg.sort(key=_sort_key, reverse=True)

    max_ratio = filter_cfg.max_simple_bg_ratio
    if target_count is not None:
        max_simple_allowed = int(math.floor(target_count * max_ratio))
        chosen_rich = rich_bg[:target_count]
        remaining_slots = target_count - len(chosen_rich)
        # Keep simple-bg within <= 12% of final selected count
        if remaining_slots > 0:
            # Fill remaining slots up to cap without violating simple / (rich + simple) <= max_ratio
            ratio_cap = (
                int(math.floor((max_ratio / max(1e-9, 1.0 - max_ratio)) * len(chosen_rich)))
                if max_ratio < 1.0
                else len(simple_bg)
            )
            take_simple = min(len(simple_bg), max_simple_allowed, remaining_slots, ratio_cap)
            chosen_simple = simple_bg[:take_simple]
        else:
            # Replace tail of rich_bg? No — preserve rich backgrounds, optionally mix up to cap
            # only if we want diversity; keeping <= max_ratio strictly holds with 0 or mixed.
            # Mix top simple_bg up to min(max_simple_allowed, len(simple_bg)) if they outrank tail.
            take_simple = min(len(simple_bg), max_simple_allowed)
            chosen_simple = simple_bg[:take_simple]
            chosen_rich = rich_bg[: target_count - take_simple]
    else:
        chosen_rich = rich_bg
        ratio_cap = (
            int(math.floor((max_ratio / max(1e-9, 1.0 - max_ratio)) * len(chosen_rich)))
            if max_ratio < 1.0
            else len(simple_bg)
        )
        chosen_simple = simple_bg[:ratio_cap]

    selected = chosen_rich + chosen_simple
    rng = random.Random(seed)
    rng.shuffle(selected)

    selected, prune_stats = prune_rare_artist_and_character_tags(
        selected, min_freq=filter_cfg.min_artist_character_freq
    )

    rating_dist = Counter(r.rating for r in selected)
    stats = {
        "input_count": len(records),
        "tech_survivors": len(survivors),
        "selected_count": len(selected),
        "simple_bg_count": len(chosen_simple),
        "simple_bg_ratio": (len(chosen_simple) / max(1, len(selected))),
        "rejected_reasons": dict(rejected_reasons),
        "rating_distribution": dict(rating_dist),
        **prune_stats,
    }
    return selected, stats
