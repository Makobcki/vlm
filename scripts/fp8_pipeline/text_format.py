"""Prompt formatting and token-budget truncation for Qwen3.5-0.8B (booru + VLM captions)."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Any

from .filtering import BooruRecord, normalize_booru_rating

# Subject-count / solo tags pulled to the front of booru prompts right after rating.
# Includes both underscore and space-separated variants for canonical matching.
COUNT_SOLO_TAGS = frozenset(
    {
        "solo",
        "1girl",
        "1 girl",
        "2girls",
        "2 girls",
        "3girls",
        "3 girls",
        "4girls",
        "4 girls",
        "5girls",
        "5 girls",
        "6+girls",
        "6+ girls",
        "multiple_girls",
        "multiple girls",
        "1boy",
        "1 boy",
        "2boys",
        "2 boys",
        "3boys",
        "3 boys",
        "4boys",
        "4 boys",
        "5boys",
        "5 boys",
        "6+boys",
        "6+ boys",
        "multiple_boys",
        "multiple boys",
        "1other",
        "1 other",
        "2others",
        "2 others",
        "multiple_others",
        "multiple others",
        "no_humans",
        "no humans",
        "solo_focus",
        "solo focus",
    }
)

# Common VLM caption opening clichés stripped in 50% of samples.
_VLM_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:the|this)\s+(?:image|photo|photograph|picture|illustration|artwork|drawing|scene)"
        r"\s+(?:depicts|shows|features|captures|presents|displays|portrays|illustrates)\s+",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:a|an)\s+(?:digital\s+)?(?:illustration|artwork|drawing|painting|photo|photograph|image|picture)"
        r"\s+(?:of|depicting|showing|featuring)\s+",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*in\s+this\s+(?:image|photo|photograph|illustration|scene)\s*,?\s*", re.IGNORECASE
    ),
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def clean_tag(tag: str) -> str:
    """Replace underscores with spaces and normalize whitespace."""
    return " ".join(tag.replace("_", " ").strip().split())


def make_token_counter(tokenizer: Any | None = None) -> Callable[[str], int]:
    """Build a fast token-length function from a HuggingFace tokenizer or whitespace fallback."""
    if tokenizer is None:
        return lambda text: len(text.split())

    def _count(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer.encode(text, add_special_tokens=False))

    return _count


def format_booru_prompt(
    record: BooruRecord,
    max_tokens: int,
    rng: random.Random,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Format a booru record for Qwen3.5 with middle-truncation preserving head and tail.

    Canonical structure:
      [rating: general/sensitive/questionable/explicit], [count/solo], [character],
      [copyright], [artist], [shuffled general tags], [year], [quality tag]

    When the formatted string exceeds `max_tokens` (64 for 512px, 128 for 1024px),
    excess `general` tags in the middle are dropped first so the beginning (including
    `rating`) and the tail (`year`, `quality tag`) are guaranteed to survive.
    """
    count_tokens = token_counter or make_token_counter(None)

    rating_word = normalize_booru_rating(record.rating, source=record.source)

    count_tags: list[str] = []
    other_general: list[str] = []
    for t in record.tags_general:
        t_norm = t.strip().lower()
        if not t_norm:
            continue
        t_cleaned = clean_tag(t_norm)
        if t_norm in COUNT_SOLO_TAGS or t_cleaned in COUNT_SOLO_TAGS:
            count_tags.append(t_cleaned)
        else:
            other_general.append(t_cleaned)

    # Deterministic per-sample shuffle of general tags
    rng.shuffle(other_general)

    characters = [clean_tag(t) for t in record.tags_character if t.strip()]
    copyrights = [clean_tag(t) for t in record.tags_copyright if t.strip()]
    artists = [clean_tag(t) for t in record.tags_artist if t.strip()]

    head_parts: list[str] = [rating_word]
    head_parts.extend(count_tags)
    head_parts.extend(characters)
    head_parts.extend(copyrights)
    head_parts.extend(artists)

    tail_parts: list[str] = []
    if record.year > 0:
        tail_parts.append(str(record.year))
    if record.quality_tag:
        tail_parts.append(clean_tag(record.quality_tag))

    def _join(head: list[str], mid: list[str], tail: list[str]) -> str:
        return ", ".join(p for p in (*head, *mid, *tail) if p)

    # First try keeping all parts
    full = _join(head_parts, other_general, tail_parts)
    full_tokens = count_tokens(full)
    if full_tokens <= max_tokens:
        return full

    # Interpolation-guided binary search for the exact maximum number of shuffled general tags
    # that fit with head + tail intact (100% identical to pure binary search, ~2x fewer calls).
    base_no_mid = _join(head_parts, [], tail_parts)
    base_tokens = count_tokens(base_no_mid)
    if base_tokens <= max_tokens:
        n_gen = len(other_general)
        lo, hi = 0, min(n_gen, max_tokens)
        best = 0
        # Initial linear estimate from (base_tokens, full_tokens) jumps near the cutoff in 1 step
        span_toks = full_tokens - base_tokens
        first_probe: int | None = None
        if n_gen > 2 and span_toks > 0:
            est = int((max_tokens - base_tokens) * n_gen / span_toks)
            first_probe = max(lo, min(hi, est))
        while lo <= hi:
            if first_probe is not None and lo <= first_probe <= hi:
                mid_n = first_probe
                first_probe = None
            else:
                mid_n = (lo + hi) // 2
            cand = _join(head_parts, other_general[:mid_n], tail_parts)
            if count_tokens(cand) <= max_tokens:
                best = mid_n
                lo = mid_n + 1
            else:
                hi = mid_n - 1
        return _join(head_parts, other_general[:best], tail_parts)

    # Extreme case: even head + tail alone exceeds max_tokens -> binary-search head from right
    # while ALWAYS preserving rating (head_parts[0]) and tail (year + quality_tag).
    lo, hi = 1, len(head_parts)
    best_head = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if count_tokens(_join(head_parts[:mid], [], tail_parts)) <= max_tokens:
            best_head = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return _join(head_parts[:best_head], [], tail_parts)


def strip_vlm_cliche(caption: str, rng: random.Random, prob: float = 0.50) -> str:
    """In `prob` (default 50%) of cases, remove boilerplate VLM openings."""
    text = " ".join(caption.replace("_", " ").strip().split())
    if not text or rng.random() >= prob:
        return text

    for pattern in _VLM_CLICHE_PATTERNS:
        replaced, n_subs = pattern.subn("", text, count=1)
        if n_subs > 0 and replaced.strip():
            cleaned = replaced.strip()
            # Capitalize first letter cleanly after stripping opening phrase
            return cleaned[0].upper() + cleaned[1:]
    return text


def truncate_to_sentence_boundary(
    text: str,
    max_tokens: int,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Truncate natural-language VLM captions strictly at sentence boundaries within `max_tokens`.

    If the entire text fits, returns it unchanged. If the first sentence alone exceeds `max_tokens`,
    trims at the last punctuation/clause boundary (`,` / `;`) or word boundary within `max_tokens`.
    """
    count_tokens = token_counter or make_token_counter(None)
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    if count_tokens(cleaned) <= max_tokens:
        return cleaned

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        candidate = " ".join([*kept, sent])
        if count_tokens(candidate) <= max_tokens:
            kept.append(sent)
        else:
            break
    if kept:
        return " ".join(kept)

    # Fallback when single first sentence exceeds max_tokens: prefer clause boundary (`,` / `;`),
    # else word boundary within `max_tokens`.
    words = sentences[0].split()
    lo, hi = 1, len(words)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if count_tokens(" ".join(words[:mid])) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    clause_idx = -1
    for idx in range(best - 1, -1, -1):
        if words[idx].endswith((",", ";")):
            clause_idx = idx
            break
    if clause_idx >= 0 and (clause_idx + 1) >= (best / 3.0):
        return " ".join(words[: clause_idx + 1]).rstrip(",;:")

    prefix = " ".join(words[:best]).rstrip(",;:")
    return prefix


def format_vlm_caption(
    caption: str,
    max_tokens: int,
    rng: random.Random,
    cliche_strip_prob: float = 0.50,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Clean underscores, probabilistically strip VLM clichés, and truncate on sentence boundary."""
    stripped = strip_vlm_cliche(caption, rng=rng, prob=cliche_strip_prob)
    return truncate_to_sentence_boundary(
        stripped, max_tokens=max_tokens, token_counter=token_counter
    )
