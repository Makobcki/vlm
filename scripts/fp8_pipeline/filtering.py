"""Uncensored technical filtering, per-year percentiles, and rare-tag pruning for booru data."""

from __future__ import annotations

import bisect
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .config import FilterConfig

# All booru ratings are explicitly permitted (ZERO censorship policy).
VALID_BOORU_RATINGS = frozenset(
    {"g", "s", "q", "e", "general", "sensitive", "questionable", "explicit"}
)


def _safe_metric(val: Any) -> float:
    """Coerce None/NaN/Inf ranking values to 0.0 so sorting and bisect never fail."""
    if val is None:
        return 0.0
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return 0.0
    return fval if math.isfinite(fval) else 0.0


@dataclass(slots=True)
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
        fav = _safe_metric(self.fav_count)
        if fav > 0.0:
            return fav
        return _safe_metric(self.score)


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


@dataclass
class BooruGlobalStats:
    """Global artist/character vocabulary and per-year ranking quantiles across a full index.

    Computed once over ``danbooru_index_<pool>.parquet`` so streaming per-bucket slices keeps
    100% of valid posts inside each opened ``.tar`` without losing global tag frequencies or
    per-year percentile calibration.
    """

    keep_artists: set[str]
    keep_characters: set[str]
    year_quantiles: dict[int, list[float]]
    total_clean_rows: int = 0


def lookup_global_percentile(
    year_quantiles: dict[int, list[float]],
    year: int,
    ranking_metric: float,
) -> float | None:
    """Look up approximate percentile rank in ``[0.0, 1.0]`` from sorted per-year quantiles."""
    q = year_quantiles.get(year)
    if not q:
        return None
    n = len(q)
    if n == 1:
        return 1.0
    metric = _safe_metric(ranking_metric)
    lo = bisect.bisect_left(q, metric)
    hi = bisect.bisect_right(q, metric) - 1
    if lo >= n:
        return 1.0
    if hi < 0:
        return 0.0
    if hi < lo:
        return (lo - 0.5) / (n - 1)
    return ((lo + hi) * 0.5) / (n - 1)


def _quality_tag_for_percentile(pct: float, filter_cfg: FilterConfig) -> str:
    """Map a within-year percentile to its canonical quality tag."""
    if pct >= filter_cfg.masterpiece_min:
        return "masterpiece"
    if pct >= filter_cfg.best_quality_min:
        return "best quality"
    if pct <= filter_cfg.low_quality_max:
        return "low quality"
    return ""


def assign_per_year_percentiles_and_quality(
    records: list[BooruRecord],
    filter_cfg: FilterConfig,
    year_quantiles: dict[int, list[float]] | None = None,
) -> list[BooruRecord]:
    """Compute within-year fav_count/score percentiles and assign quality tags.

    When ``year_quantiles`` is supplied (computed globally over the full index), each record's
    percentile is looked up against the global per-year distribution; any year missing from
    ``year_quantiles`` falls back to within-batch sorting.

    Rules:
      - Top 10% (percentile >= 0.90) -> "masterpiece"
      - 10%..35% (0.65 <= percentile < 0.90) -> "best quality"
      - Bottom 10% of tech-filter survivors (percentile <= 0.10) -> "low quality"
      - Remaining middle -> "" (no explicit quality tag)
    """
    fallback_by_year: dict[int, list[BooruRecord]] = defaultdict(list)
    if year_quantiles is not None:
        for rec in records:
            pct = lookup_global_percentile(year_quantiles, rec.year, rec.ranking_metric)
            if pct is None:
                fallback_by_year[rec.year].append(rec)
            else:
                rec.percentile = pct
                rec.quality_tag = _quality_tag_for_percentile(pct, filter_cfg)
    else:
        for rec in records:
            fallback_by_year[rec.year].append(rec)

    for _year, group in fallback_by_year.items():
        group.sort(key=lambda r: (r.ranking_metric, r.post_id))
        n = len(group)
        if n == 1:
            group[0].percentile = 1.0
            group[0].quality_tag = _quality_tag_for_percentile(1.0, filter_cfg)
            continue
        denom = n - 1
        lo = 0
        while lo < n:
            m_val = group[lo].ranking_metric
            hi = lo
            while hi + 1 < n and group[hi + 1].ranking_metric == m_val:
                hi += 1
            pct = ((lo + hi) * 0.5) / denom
            q_tag = _quality_tag_for_percentile(pct, filter_cfg)
            for idx in range(lo, hi + 1):
                group[idx].percentile = pct
                group[idx].quality_tag = q_tag
            lo = hi + 1
    return records


def prune_rare_artist_and_character_tags(
    records: list[BooruRecord],
    min_freq: int = 25,
    keep_artists: set[str] | None = None,
    keep_characters: set[str] | None = None,
) -> tuple[list[BooruRecord], dict[str, int]]:
    """Strip artist and character tags occurring fewer than `min_freq` times.

    When ``keep_artists`` / ``keep_characters`` are provided (from global index counts),
    filtering uses those global vocabularies instead of recounting only the local batch.

    Args:
        records: Filtered BooruRecord list.
        min_freq: Minimum occurrence frequency (default 25) when counting locally.
        keep_artists: Optional precomputed global set of allowed artist tags.
        keep_characters: Optional precomputed global set of allowed character tags.

    Returns:
        Tuple of (updated records, summary stats dict).
    """
    if keep_artists is None:
        artist_counts: Counter[str] = Counter()
        for rec in records:
            artist_counts.update(set(rec.tags_artist))
        eff_keep_artists = {t for t, c in artist_counts.items() if c >= min_freq}
    else:
        eff_keep_artists = keep_artists

    if keep_characters is None:
        char_counts: Counter[str] = Counter()
        for rec in records:
            char_counts.update(set(rec.tags_character))
        eff_keep_chars = {t for t, c in char_counts.items() if c >= min_freq}
    else:
        eff_keep_chars = keep_characters

    removed_artist_occ = 0
    removed_char_occ = 0
    seen_artists_kept: set[str] = set()
    seen_chars_kept: set[str] = set()
    for rec in records:
        orig_a = len(rec.tags_artist)
        orig_c = len(rec.tags_character)
        rec.tags_artist = [t for t in rec.tags_artist if t in eff_keep_artists]
        rec.tags_character = [t for t in rec.tags_character if t in eff_keep_chars]
        removed_artist_occ += orig_a - len(rec.tags_artist)
        removed_char_occ += orig_c - len(rec.tags_character)
        seen_artists_kept.update(rec.tags_artist)
        seen_chars_kept.update(rec.tags_character)

    stats = {
        "unique_artists_kept": len(seen_artists_kept),
        "unique_characters_kept": len(seen_chars_kept),
        "removed_artist_occurrences": removed_artist_occ,
        "removed_character_occurrences": removed_char_occ,
    }
    return records, stats


def _tag_lists_hit(rec: BooruRecord, needle_lower: frozenset[str]) -> bool:
    """Return True if any tag matches `needle_lower` without allocating intermediate sets."""
    for lst in (
        rec.tags_general,
        rec.tags_character,
        rec.tags_copyright,
        rec.tags_artist,
        rec.tags_meta,
    ):
        for t in lst:
            if t in needle_lower or (not t.islower() and t.lower() in needle_lower):
                return True
    return False


def filter_booru_records(
    records: list[BooruRecord],
    filter_cfg: FilterConfig,
    min_short_side: int,
    priority_years: tuple[int, int] = (2018, 2026),
    min_percentile: float = 0.0,
    target_count: int | None = None,
    seed: int = 42,
    global_stats: BooruGlobalStats | None = None,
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
    blacklist = frozenset(t.strip().lower() for t in filter_cfg.technical_blacklist if t)
    simple_bg_set = frozenset(t.strip().lower() for t in filter_cfg.simple_bg_tags if t)
    min_bytes = int(filter_cfg.min_file_bytes)
    max_ar = float(filter_cfg.max_aspect_ratio)
    has_blacklist = bool(blacklist)
    has_simple_bg = bool(simple_bg_set)

    survivors: list[BooruRecord] = []
    rejected_reasons: Counter[str] = Counter()

    for rec in records:
        w = rec.width
        h = rec.height
        if w <= 0 or h <= 0:
            rejected_reasons["invalid_dimensions"] += 1
            continue
        if rec.file_size < min_bytes:
            rejected_reasons["file_too_small"] += 1
            continue
        if (w if w < h else h) < min_short_side:
            rejected_reasons["low_resolution"] += 1
            continue
        if (w / h if w >= h else h / w) > max_ar:
            rejected_reasons["extreme_aspect_ratio"] += 1
            continue

        if has_blacklist and _tag_lists_hit(rec, blacklist):
            rejected_reasons["technical_blacklist"] += 1
            continue

        survivors.append(rec)

    # Assign per-year percentiles & quality tags (global quantiles when available)
    assign_per_year_percentiles_and_quality(
        survivors,
        filter_cfg,
        year_quantiles=global_stats.year_quantiles if global_stats is not None else None,
    )

    if min_percentile > 0.0:
        survivors = [r for r in survivors if r.percentile >= min_percentile]

    # Separate into simple-background vs rich-background, prioritizing priority_years & percentile
    y_min, y_max = priority_years

    def _sort_key(r: BooruRecord) -> tuple[int, float, int]:
        in_priority = 1 if (y_min <= r.year <= y_max) else 0
        return (in_priority, r.percentile, r.post_id)

    rich_bg: list[BooruRecord] = []
    simple_bg: list[BooruRecord] = []
    if has_simple_bg:
        for rec in survivors:
            if _tag_lists_hit(rec, simple_bg_set):
                simple_bg.append(rec)
            else:
                rich_bg.append(rec)
    else:
        rich_bg = list(survivors)

    rich_bg.sort(key=_sort_key, reverse=True)
    simple_bg.sort(key=_sort_key, reverse=True)

    raw_ratio = _safe_metric(filter_cfg.max_simple_bg_ratio)
    max_ratio = min(1.0, max(0.0, raw_ratio))
    if target_count is not None:
        eff_target = max(0, int(target_count))
        max_simple_allowed = int(math.floor(eff_target * max_ratio))
        chosen_rich = rich_bg[:eff_target]
        remaining_slots = eff_target - len(chosen_rich)
        # Keep simple-bg within <= max_ratio of final selected count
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
            # Only evict tail of chosen_rich in favor of simple_bg when simple_bg strictly outranks
            # the evicted rich_bg item, while respecting max_simple_allowed.
            chosen_simple = []
            max_swap = min(len(simple_bg), max_simple_allowed, len(chosen_rich))
            for cand in simple_bg[:max_swap]:
                if _sort_key(cand) > _sort_key(chosen_rich[-1]):
                    chosen_rich.pop()
                    chosen_simple.append(cand)
                else:
                    break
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
        selected,
        min_freq=filter_cfg.min_artist_character_freq,
        keep_artists=global_stats.keep_artists if global_stats is not None else None,
        keep_characters=global_stats.keep_characters if global_stats is not None else None,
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
