"""Stable identifiers: split buckets, per-clip cell decisions and clip ids.

Everything in this module is a *pure function of strings*: a clip's split, whether
it receives noise and/or a distortion, and its public id are all derived from the
corpus code and the source file id by hashing, never from list positions or corpus
size. Adding or removing clips therefore never moves another clip, and every stage
of the pipeline (planning, injection, formatting, evaluation) agrees on the answer
without sharing state.

**Keep these stable within a dataset.** The corpus code, the id format
``<prefix>-<code>-<lang>-<sha1[:12]>``, the MD5 bucketing with its ``seed:key``
string, the cumulative-ratio float comparison, the per-clip
``random.Random(f"{seed}:{file_id}")`` stream and every default value decide which
clip lands in which split and what it is called. Changing any of them for an
existing corpus re-splits it and renames its clips.

Functions
---------
``stable_bucket(key, ratios, seed=42)``
    Map a stable string to a bucket index ``0..len(ratios)-1`` by MD5.
``speech_split_for(code, key, ratios=(0.90, 0.05, 0.05), seed=42)``
    ``"train" | "val" | "test"`` for a speech clip, hashing ``f"{code}:{key}"``.
    ``key`` is normally the file id; a split grouped by speaker passes the speaker
    id instead.
``decide_cells(file_id, seed, mix_ratios) -> (add_noise, add_distortion)``
    The four-cell decision (clean / noise only / distortion only / both). It is the
    *first* draw of the per-clip random stream that the injection step seeds
    identically, so the plan can be computed without running injection.
``make_clip_id(prefix, code, file_id, lang=None)``
    The public clip id; the digest covers ``f"{code}/{file_id}"`` (the split is
    not part of it).
``corpus_code_of(clip_id)``
    The single place that parses a clip id: the corpus code is segment 1 of the
    ``-``-separated id. This is the inverse of :func:`make_clip_id` and also
    accepts ids of the form ``<prefix>-<code>-<subset>-<sha1[:8]>``, which keep
    the code at the same index.
``validate_corpus_code(code)``
    Enforce ``^[A-Za-z0-9]+$`` so that a code can never break id parsing.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Mapping, Sequence

from autosqa.core.errors import ContractError

__all__ = [
    "CORPUS_CODE_RE",
    "SPLITS",
    "corpus_code_of",
    "decide_cells",
    "make_clip_id",
    "speech_split_for",
    "stable_bucket",
    "validate_corpus_code",
]

#: Split names in bucket order; ``stable_bucket`` indices map onto this tuple.
SPLITS = ("train", "val", "test")

#: A corpus code is a plain alphanumeric token: it sits between ``-`` separators in
#: every clip id, so it may not contain ``-`` (or anything else surprising).
CORPUS_CODE_RE = re.compile(r"[A-Za-z0-9]+")  # applied with fullmatch: exactly ^[A-Za-z0-9]+$, no trailing newline


def stable_bucket(key: str, ratios: Sequence[float], seed: int = 42) -> int:
    """Map a stable id to a bucket index by MD5, so buckets do not drift when the
    corpus gains or loses rows.

    ``key`` is hashed as ``f"{seed}:{key}"``; the digest is reduced to a number in
    ``[0, 1)`` with seven decimal digits of resolution and compared against the
    cumulative ratios in order. If the ratios sum to less than one, keys beyond the
    last cumulative bound fall into the last bucket.
    """
    h = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest(), 16)  # str.encode() is UTF-8
    x = (h % 10_000_000) / 10_000_000.0
    acc = 0.0
    for i, r in enumerate(ratios):
        acc += r
        if x < acc:
            return i
    return len(ratios) - 1


def speech_split_for(
    code: str,
    key: str,
    ratios: Sequence[float] = (0.90, 0.05, 0.05),
    seed: int = 42,
) -> str:
    """Which split a speech clip belongs to: a pure function of ``f"{code}:{key}"``.

    Every stage that has the corpus code and the file id can recompute this, so
    nothing depends on list position or corpus size. ``ratios`` are in
    :data:`SPLITS` order.
    """
    return SPLITS[stable_bucket(f"{code}:{key}", ratios, seed)]


def decide_cells(file_id: str, seed: int, mix_ratios: Mapping[str, float]) -> tuple[bool, bool]:
    """Replicate the injection step's four-cell sampler exactly.

    The injection step seeds its per-clip random stream on ``f"{seed}:{file_id}"``
    and consumes exactly one ``random()`` before any other draw; this function
    performs that draw and nothing else, so the noise/distortion decision is
    reproducible without running injection. ``mix_ratios`` holds ``clean``,
    ``noise_only`` and ``distortion_only`` (defaults 0.20 / 0.35 / 0.20); the
    remainder is ``noise_and_distortion``.

    Returns ``(add_noise, add_distortion)``.
    """
    rng = random.Random(f"{seed}:{file_id}")
    rv = rng.random()
    p_clean = mix_ratios.get("clean", 0.20)
    p_no = mix_ratios.get("noise_only", 0.35)
    p_do = mix_ratios.get("distortion_only", 0.20)
    if rv < p_clean:
        return False, False
    if rv < p_clean + p_no:
        return True, False
    if rv < p_clean + p_no + p_do:
        return False, True
    return True, True


def make_clip_id(prefix: str, code: str, file_id: str, *, lang: str | None = None) -> str:
    """Content-addressed clip id ``<prefix>-<code>-<lang>-<sha1(code/file_id)[:12]>``.

    Without ``lang`` (``None`` or empty) the language segment is omitted:
    ``<prefix>-<code>-<sha1[:12]>``. The corpus code is hashed in, so two corpora
    sharing a file id cannot collide, and the id is deliberately not versioned:
    the same source utterance keeps the same id across dataset iterations.
    Byte-identical to the ids of the released AutoSQA-1k data.

    Segment 1 is the corpus code and the last segment the digest; nothing may
    read segment 2. ``code`` must satisfy :func:`validate_corpus_code` and
    ``prefix`` may not contain ``-``, otherwise :func:`corpus_code_of` could not
    invert the id.
    """
    validate_corpus_code(code)
    if not isinstance(prefix, str) or not prefix or "-" in prefix:
        raise ContractError(f"clip id prefix {prefix!r} must be a non-empty string without '-'")
    key = f"{code}/{file_id}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{code}-{lang}-{h}" if lang else f"{prefix}-{code}-{h}"


def corpus_code_of(clip_id: str) -> str:
    """Recover the corpus code from a clip id produced by :func:`make_clip_id`.

    The code is the second ``-``-separated segment; the id needs at least three
    segments (prefix, code, digest). The earlier ``<prefix>-<code>-<subset>-<sha1[:8]>``
    scheme kept the code at the same index, so ids of that form parse as well.
    Raises :class:`ContractError` for anything else.
    """
    if not isinstance(clip_id, str):
        raise ContractError(f"clip id must be a string, got {type(clip_id).__name__}: {clip_id!r}")
    parts = clip_id.split("-")
    if len(parts) < 3:
        raise ContractError(
            f"malformed clip id {clip_id!r}: expected '<prefix>-<code>-[<lang>-]<digest>' "
            f"with at least three '-'-separated segments, got {len(parts)}"
        )
    code = parts[1]
    if not CORPUS_CODE_RE.fullmatch(code):
        raise ContractError(f"malformed clip id {clip_id!r}: corpus code segment {code!r} is not alphanumeric")
    return code


def validate_corpus_code(code: str) -> str:
    """Return ``code`` if it matches ``^[A-Za-z0-9]+$``, else raise :class:`ContractError`.

    The corpus configuration layer calls this when it reads ``code`` from YAML and
    should re-raise as a configuration error naming the key.
    """
    if not isinstance(code, str) or not CORPUS_CODE_RE.fullmatch(code):
        raise ContractError(f"invalid corpus code {code!r}: must match ^[A-Za-z0-9]+$ (letters and digits only)")
    return code
