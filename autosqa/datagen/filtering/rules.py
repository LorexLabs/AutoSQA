"""Selection rules: pure functions ``list[ClipRecord] -> list[ClipRecord]`` and the registry that names them.

A rule sees the whole corpus (scan records joined with the labelers' scores)
and returns the clips to keep. The corpus YAML lists rules in order under
``filtering.rules``; each entry is ``{rule: <name>, ...params}``. ``<name>``
is a ``SELECT_RULES`` key or any registry spelling (``pkg.mod:func``,
``./my_rules.py:func``).

Two shapes of Python object are accepted behind a name:

* a **rule function** whose first parameter is ``clips``; extra parameters
  come from the YAML::

      def keep_long_transcripts(clips, min_words=5):
          return [c for c in clips if len(c.meta.get("transcript", "").split()) >= min_words]

* a **rule factory** (the built-ins): called with the YAML parameters, returns
  a rule.

Built-in rules
--------------
``gate(field, threshold, op=">")``
    Keep clips whose ``field`` satisfies ``value <op> threshold``. The default
    operator is the strict ``>`` (``distillmos > 4.0`` built AutoSQA-1k); pass
    ``op: ">="`` for an inclusive gate.
``top_hours(hours, rank_by, descending=True)``
    Sort by ``rank_by`` (stable; ties keep the incoming order) and accumulate
    durations greedily; the first clip that would push the total *over*
    ``hours`` is not taken and the accumulation stops there
    (``if acc + dur > target: break``).
``duration_bounds(min_sec=None, max_sec=None)``
    Inclusive bounds (``min_dur <= dur <= max_dur``).
``per_speaker_cap(n, rank_by, descending=True, by="speaker")``
    Keep the ``n`` best-ranked clips of each speaker; ties broken by
    ``file_id``.
``exclude_speakers(ids=None, csv=None, by="speaker")``
    Drop the listed speakers.
``balanced_top_hours(hours, rank_by, balance_by="gender", classes=None,
cap_hours_per_speaker=None, speaker_field="speaker", on_shortfall="error", descending=True)``
    Select ``hours`` in total, split equally over the classes of ``balance_by``
    (for example 125 h female + 125 h male), best clips first. All clips are put
    in ONE global order (``rank_by``: a field, or ``{field: weight, ...}`` whose
    values are rank-normalised to [0, 1] and averaged with the weights; ties by
    ``file_id``) and taken greedily: a clip is skipped when its class already
    has its share, or when its speaker would exceed ``cap_hours_per_speaker``
    (optional; limits how much of the set one speaker may supply). A class
    stops once it has reached its share, so its last clip may overshoot it by
    less than one clip. Before selecting, the rule checks that every class can
    supply its share (after the cap) and reports the tightest feasible cap.
    ``on_shortfall`` when a class cannot: ``error`` (package default),
    ``equalize`` (lower every class to what the scarcest class can supply, so
    the set stays balanced but is smaller than ``hours``) or ``take_available``
    (the short class keeps what it has; the set is unbalanced). Every clip must
    carry ``balance_by`` with a value in ``classes`` (default: all values seen),
    and ``speaker_field`` when a cap is set.
``chain(rules)``
    Apply rules in order; the ``filtering.rules`` list is one chain.

Every rule refuses a clip that lacks a field it needs (absent or ``None``)
and lists the offending ids; there is no silent default value.
"""

from __future__ import annotations

import csv
import functools
import inspect
import math
import operator
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError, RegistryError
from autosqa.core.registry import SELECT_RULES
from autosqa.datagen.corpus.manifest import ClipRecord, format_id_list, total_hours

__all__ = [
    "BaseRule",
    "ChainRule",
    "FunctionRule",
    "Rule",
    "build_chain",
    "build_rule",
    "chain",
    "duration_bounds",
    "exclude_speakers",
    "gate",
    "balanced_top_hours",
    "per_speaker_cap",
    "rank_value",
    "top_hours",
]

Rule = Callable[[list[ClipRecord]], list[ClipRecord]]
_OPS: dict[str, Callable[[Any, Any], bool]] = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _field(clip: ClipRecord, name: str) -> Any:
    if name == "file_id":
        return clip.file_id
    if name == "audio_path":
        return clip.audio_path
    if name == "duration":
        return clip.duration
    return clip.meta.get(name)


def rank_value(clip: ClipRecord, fields: Sequence[str]) -> Any:
    """The first non-missing value among ``fields`` (``None`` when all are missing)."""
    for name in fields:
        value = _field(clip, name)
        if not _is_missing(value):
            return value
    return None


def _numeric_values(clips: Sequence[ClipRecord], fields: Sequence[str], rule: str) -> list[float]:
    missing: list[str] = []
    bad: list[str] = []
    values: list[float] = []
    for clip in clips:
        value = rank_value(clip, fields)
        if value is None:
            missing.append(clip.file_id)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            bad.append(f"{clip.file_id}={value!r}")
        else:
            values.append(float(value))
    label = fields[0] if len(fields) == 1 else "/".join(fields)
    if missing:
        raise ContractError(
            f"rule {rule}: field '{label}' is missing on {len(missing)} clip(s) -- every clip must carry it "
            f"(is the labeler that writes it listed under filtering.labelers?): {format_id_list(missing)}"
        )
    if bad:
        raise ContractError(f"rule {rule}: field '{label}' is not numeric on {len(bad)} clip(s): {format_id_list(bad)}")
    return values


def _fields(rank_by: Any, rule: str, param: str = "rank_by") -> tuple[str, ...]:
    if isinstance(rank_by, str) and rank_by.strip():
        return (rank_by,)
    if isinstance(rank_by, (list, tuple)) and rank_by and all(isinstance(x, str) and x.strip() for x in rank_by):
        return tuple(rank_by)
    raise ConfigError(f"rule {rule}: {param} must be a field name or a non-empty list of field names, got {rank_by!r}", path=param)


def _number(value: Any, rule: str, param: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(float(value)):
        raise ConfigError(f"rule {rule}: {param} must be a number, got {value!r}", path=param)
    if positive and value <= 0:
        raise ConfigError(f"rule {rule}: {param} must be > 0, got {value!r}", path=param)
    return float(value)


def _string(value: Any, rule: str, param: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"rule {rule}: {param} must be a non-empty string, got {value!r}", path=param)
    return value


def _op(value: Any, rule: str) -> Callable[[Any, Any], bool]:
    if value not in _OPS:
        raise ConfigError(f"rule {rule}: op must be one of {list(_OPS)}, got {value!r}", path="op")
    return _OPS[value]


class BaseRule:
    """A callable rule that remembers its parameters and reports on its last call."""

    rule_name: str = "rule"

    def __init__(self, **params: Any):
        self.params: dict[str, Any] = params
        self.report: dict[str, Any] = {}

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        raise NotImplementedError

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{self.rule_name}({args})"

    def rank_fields(self) -> tuple[str, ...]:
        """Fields this rule ranks by (for the selection report's score statistics)."""
        return ()


# -- built-ins ---------------------------------------------------------------------------------


class GateRule(BaseRule):
    rule_name = "gate"

    def __init__(self, field: str, threshold: float, op: str = ">"):
        super().__init__(field=field, threshold=threshold, op=op)
        self.field = _string(field, "gate", "field")
        self.threshold = _number(threshold, "gate", "threshold")
        self.compare = _op(op, "gate")

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        values = _numeric_values(clips, (self.field,), self.rule_name)
        kept = [c for c, v in zip(clips, values, strict=True) if self.compare(v, self.threshold)]
        self.report = {"threshold": self.threshold, "op": self.params["op"]}
        return kept


class TopHoursRule(BaseRule):
    rule_name = "top_hours"

    def __init__(self, hours: float, rank_by: str | Sequence[str], descending: bool = True):
        super().__init__(hours=hours, rank_by=rank_by, descending=descending)
        self.hours = _number(hours, "top_hours", "hours", positive=True)
        self.fields = _fields(rank_by, "top_hours")
        if not isinstance(descending, bool):
            raise ConfigError("rule top_hours: descending must be true or false", path="descending")
        self.descending = descending

    def rank_fields(self) -> tuple[str, ...]:
        return self.fields

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        values = _numeric_values(clips, self.fields, self.rule_name)
        order = sorted(range(len(clips)), key=lambda i: values[i], reverse=self.descending)  # stable
        target = self.hours * 3600.0
        acc = 0.0
        kept: list[ClipRecord] = []
        crossed = False
        for i in order:
            clip = clips[i]
            if acc + clip.duration > target:
                crossed = True
                break
            kept.append(clip)
            acc += clip.duration
        self.report = {
            "target_hours": self.hours,
            "selected_hours": acc / 3600.0,
            "stopped_at_crossing_clip": crossed,
            "rank_by": list(self.fields),
        }
        return kept


class DurationBoundsRule(BaseRule):
    rule_name = "duration_bounds"

    def __init__(self, min_sec: float | None = None, max_sec: float | None = None):
        super().__init__(min_sec=min_sec, max_sec=max_sec)
        if min_sec is None and max_sec is None:
            raise ConfigError("rule duration_bounds: give min_sec and/or max_sec", path="min_sec")
        self.min_sec = _number(min_sec, "duration_bounds", "min_sec") if min_sec is not None else None
        self.max_sec = _number(max_sec, "duration_bounds", "max_sec") if max_sec is not None else None
        if self.min_sec is not None and self.max_sec is not None and self.min_sec > self.max_sec:
            raise ConfigError("rule duration_bounds: min_sec must not exceed max_sec", path="min_sec")

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        lo, hi = self.min_sec, self.max_sec
        kept = [c for c in clips if (lo is None or c.duration >= lo) and (hi is None or c.duration <= hi)]
        self.report = {"min_sec": lo, "max_sec": hi}
        return kept


def _group_by(clips: Sequence[ClipRecord], field: str, rule: str) -> dict[str, list[ClipRecord]]:
    groups: dict[str, list[ClipRecord]] = {}
    missing: list[str] = []
    for clip in clips:
        key = _field(clip, field)
        if _is_missing(key) or key == "":
            missing.append(clip.file_id)
            continue
        groups.setdefault(str(key), []).append(clip)
    if missing:
        raise ContractError(
            f"rule {rule}: field '{field}' is missing on {len(missing)} clip(s); a speaker column is required "
            f"(local_dir: speaker regex or metadata_csv): {format_id_list(missing)}"
        )
    return groups


def _ranked(clips: Sequence[ClipRecord], fields: Sequence[str], rule: str, descending: bool) -> list[ClipRecord]:
    values = _numeric_values(clips, fields, rule)
    order = sorted(range(len(clips)), key=lambda i: ((-values[i] if descending else values[i]), clips[i].file_id))
    return [clips[i] for i in order]


class PerSpeakerCapRule(BaseRule):
    rule_name = "per_speaker_cap"

    def __init__(self, n: int, rank_by: str | Sequence[str], descending: bool = True, by: str = "speaker"):
        super().__init__(n=n, rank_by=rank_by, descending=descending, by=by)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ConfigError(f"rule per_speaker_cap: n must be a positive integer, got {n!r}", path="n")
        self.n = n
        self.fields = _fields(rank_by, "per_speaker_cap")
        self.descending = bool(descending)
        self.by = _string(by, "per_speaker_cap", "by")

    def rank_fields(self) -> tuple[str, ...]:
        return self.fields

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        keep_ids: set[str] = set()
        groups = _group_by(clips, self.by, self.rule_name)
        for members in groups.values():
            keep_ids.update(c.file_id for c in _ranked(members, self.fields, self.rule_name, self.descending)[: self.n])
        kept = [c for c in clips if c.file_id in keep_ids]
        self.report = {"n": self.n, "speakers": len(groups), "speakers_capped": sum(1 for m in groups.values() if len(m) > self.n)}
        return kept


class ExcludeSpeakersRule(BaseRule):
    rule_name = "exclude_speakers"
    path_params = ("csv",)

    def __init__(self, ids: Sequence[str] | None = None, csv: str | Path | None = None, by: str = "speaker"):
        super().__init__(ids=list(ids) if ids is not None else None, csv=str(csv) if csv is not None else None, by=by)
        self.by = _string(by, "exclude_speakers", "by")
        excluded: set[str] = set()
        if ids is not None:
            if not isinstance(ids, (list, tuple)) or not all(isinstance(x, (str, int)) for x in ids):
                raise ConfigError("rule exclude_speakers: ids must be a list of speaker ids", path="ids")
            excluded.update(str(x) for x in ids)
        if csv is not None:
            path = Path(csv)
            if not path.is_file():
                raise ConfigError(f"rule exclude_speakers: csv file not found: {path}", path="csv")
            with open(path, newline="", encoding="utf-8") as fh:
                reader = _csv.DictReader(fh)
                if reader.fieldnames is None or self.by not in reader.fieldnames:
                    raise ConfigError(f"rule exclude_speakers: {path} has no column '{self.by}'", path="csv")
                for row_no, row in enumerate(reader, 2):
                    value = str(row[self.by] or "").strip()
                    if not value:
                        raise ConfigError(
                            f"rule exclude_speakers: {path} row {row_no} has an empty '{self.by}' (remove the row or fill it in)",
                            path="csv",
                        )
                    excluded.add(value)
        if not excluded:
            raise ConfigError("rule exclude_speakers: no speaker ids given (ids and/or csv)", path="ids")
        self.excluded = excluded

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        groups = _group_by(clips, self.by, self.rule_name)
        hit = sorted(s for s in self.excluded if s in groups)
        kept = [c for c in clips if str(_field(c, self.by)) not in self.excluded]
        self.report = {"excluded": sorted(self.excluded), "present_in_corpus": hit}
        return kept


_csv = csv  # keep the module name free for the ``csv=`` parameter above


def _rank_weights(rank_by: Any, rule: str) -> dict[str, float]:
    """``rank_by`` as ``{field: weight}``: a field name means weight 1."""
    if isinstance(rank_by, str) and rank_by.strip():
        return {rank_by: 1.0}
    if isinstance(rank_by, Mapping) and rank_by:
        weights: dict[str, float] = {}
        for field, weight in rank_by.items():
            if not isinstance(field, str) or not field.strip():
                raise ConfigError(f"rule {rule}: rank_by keys must be field names, got {field!r}", path="rank_by")
            w = _number(weight, rule, f"rank_by.{field}")
            if w < 0:
                raise ConfigError(f"rule {rule}: rank_by weights must be >= 0, got {field}: {weight!r}", path=f"rank_by.{field}")
            weights[field] = w
        if sum(weights.values()) <= 0:
            raise ConfigError(f"rule {rule}: at least one rank_by weight must be > 0", path="rank_by")
        return weights
    raise ConfigError(
        f"rule {rule}: rank_by must be a field name or a mapping {{field: weight}}, got {rank_by!r}", path="rank_by"
    )


def _rank_normalised(values: Sequence[float]) -> list[float]:
    """Each value's rank scaled to [0, 1] (lowest 0, highest 1); equal values share their mean rank."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    scale = max(n - 1, 1)
    return [r / scale for r in ranks]


def _tightest_cap(speaker_secs: Sequence[float], target_sec: float) -> float | None:
    """Smallest per-speaker cap (seconds) with ``sum(min(h, cap)) >= target``; ``None`` when even no cap is enough."""
    if sum(speaker_secs) < target_sec:
        return None
    lo, hi = 0.0, max(speaker_secs)
    for _ in range(80):
        mid = (lo + hi) / 2
        if sum(min(h, mid) for h in speaker_secs) >= target_sec:
            hi = mid
        else:
            lo = mid
    return hi


class BalancedTopHoursRule(BaseRule):
    rule_name = "balanced_top_hours"
    _SHORTFALLS = ("error", "equalize", "take_available")

    def __init__(
        self,
        hours: float,
        rank_by: str | Mapping[str, float],
        balance_by: str = "gender",
        classes: Sequence[str] | None = None,
        cap_hours_per_speaker: float | None = None,
        speaker_field: str = "speaker",
        on_shortfall: str = "error",
        descending: bool = True,
    ):
        rule = self.rule_name
        super().__init__(
            hours=hours, rank_by=dict(rank_by) if isinstance(rank_by, Mapping) else rank_by, balance_by=balance_by,
            classes=list(classes) if classes is not None else None, cap_hours_per_speaker=cap_hours_per_speaker,
            speaker_field=speaker_field, on_shortfall=on_shortfall, descending=descending,
        )
        self.total_sec = _number(hours, rule, "hours", positive=True) * 3600.0
        self.weights = _rank_weights(rank_by, rule)
        self.balance_by = _string(balance_by, rule, "balance_by")
        if classes is not None and (
            not isinstance(classes, (list, tuple)) or not classes or len({str(c) for c in classes}) != len(classes)
        ):
            raise ConfigError(f"rule {rule}: classes must be a list of distinct values or null", path="classes")
        self.classes = [str(c) for c in classes] if classes is not None else None
        self.cap_sec = None
        if cap_hours_per_speaker is not None:
            self.cap_sec = _number(cap_hours_per_speaker, rule, "cap_hours_per_speaker", positive=True) * 3600.0
        self.speaker_field = _string(speaker_field, rule, "speaker_field")
        if on_shortfall not in self._SHORTFALLS:
            raise ConfigError(f"rule {rule}: on_shortfall must be one of {list(self._SHORTFALLS)}", path="on_shortfall")
        self.on_shortfall = on_shortfall
        if not isinstance(descending, bool):
            raise ConfigError(f"rule {rule}: descending must be true or false", path="descending")
        self.descending = descending

    def rank_fields(self) -> tuple[str, ...]:
        return tuple(f for f, w in self.weights.items() if w > 0)

    def _order(self, clips: Sequence[ClipRecord]) -> list[int]:
        rule = self.rule_name
        sign = -1.0 if self.descending else 1.0
        if len(self.weights) == 1:
            (field,) = self.weights
            values = _numeric_values(clips, (field,), rule)
            return sorted(range(len(clips)), key=lambda i: (sign * values[i], clips[i].file_id))
        total_w = sum(self.weights.values())
        score = [0.0] * len(clips)
        for field, w in self.weights.items():
            if w == 0:
                continue
            for i, r in enumerate(_rank_normalised(_numeric_values(clips, (field,), rule))):
                score[i] += w * r / total_w
        return sorted(range(len(clips)), key=lambda i: (sign * score[i], clips[i].file_id))

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        rule = self.rule_name
        class_of: dict[str, str] = {}
        missing: list[str] = []
        for clip in clips:
            value = _field(clip, self.balance_by)
            if _is_missing(value) or value == "":
                missing.append(clip.file_id)
            else:
                class_of[clip.file_id] = str(value)
        if missing:
            raise ContractError(
                f"rule {rule}: field '{self.balance_by}' is missing on {len(missing)} clip(s) "
                f"(add it to the manifest, or drop those clips with an earlier rule): {format_id_list(missing)}"
            )
        classes = self.classes if self.classes is not None else sorted(set(class_of.values()))
        if not classes:
            raise ContractError(f"rule {rule}: no clips to select from")
        outside = sorted(fid for fid, c in class_of.items() if c not in classes)
        if outside:
            raise ContractError(
                f"rule {rule}: {len(outside)} clip(s) have a '{self.balance_by}' value outside {classes} "
                f"(drop them with an earlier rule, or list the value under classes): {format_id_list(outside)}"
            )
        speaker_of: dict[str, str] = {}
        if self.cap_sec is not None:
            no_speaker = []
            for clip in clips:
                spk = _field(clip, self.speaker_field)
                if _is_missing(spk) or spk == "":
                    no_speaker.append(clip.file_id)
                else:
                    speaker_of[clip.file_id] = str(spk)
            if no_speaker:
                raise ContractError(
                    f"rule {rule}: cap_hours_per_speaker needs '{self.speaker_field}', missing on "
                    f"{len(no_speaker)} clip(s): {format_id_list(no_speaker)}"
                )

        # feasibility, before any selection
        share = self.total_sec / len(classes)
        spk_secs: dict[str, dict[str, float]] = {c: {} for c in classes}
        avail = dict.fromkeys(classes, 0.0)
        for clip in clips:
            c = class_of[clip.file_id]
            avail[c] += clip.duration
            key = speaker_of.get(clip.file_id, clip.file_id)
            spk_secs[c][key] = spk_secs[c].get(key, 0.0) + clip.duration
        capped = {
            c: (sum(min(h, self.cap_sec) for h in spk_secs[c].values()) if self.cap_sec is not None else avail[c])
            for c in classes
        }
        tightest = {
            c: (None if self.cap_sec is None else _tightest_cap(list(spk_secs[c].values()), share)) for c in classes
        }
        short = [c for c in classes if capped[c] < share]
        if short and self.on_shortfall == "error":
            detail = "; ".join(
                f"{c}: {capped[c] / 3600:.2f} h available"
                + (f" after the {self.cap_sec / 3600:g} h/speaker cap ({avail[c] / 3600:.2f} h before it)" if self.cap_sec else "")
                + f", {share / 3600:.2f} h needed"
                for c in short
            )
            raise ContractError(
                f"rule {rule}: the classes of '{self.balance_by}' cannot each supply {share / 3600:.2f} h: {detail}. "
                "Lower hours, raise or drop cap_hours_per_speaker, loosen an earlier gate, or set on_shortfall to "
                "equalize / take_available"
            )
        need = dict.fromkeys(classes, share)
        if short and self.on_shortfall == "equalize":
            need = dict.fromkeys(classes, min(share, *capped.values()))

        got = dict.fromkeys(classes, 0.0)
        used: dict[str, float] = {}
        keep: set[str] = set()
        for i in self._order(clips):
            clip = clips[i]
            c = class_of[clip.file_id]
            if got[c] >= need[c]:
                continue
            if self.cap_sec is not None:
                spk = speaker_of[clip.file_id]
                if used.get(spk, 0.0) + clip.duration > self.cap_sec:
                    continue
                used[spk] = used.get(spk, 0.0) + clip.duration
            keep.add(clip.file_id)
            got[c] += clip.duration
            if all(got[k] >= need[k] for k in classes):
                break

        kept = [c for c in clips if c.file_id in keep]
        speakers = {c: set() for c in classes}
        for clip in kept:
            speakers[class_of[clip.file_id]].add(speaker_of.get(clip.file_id) or str(_field(clip, self.speaker_field)))
        per_speaker: dict[str, float] = {}
        for clip in kept:
            spk = speaker_of.get(clip.file_id) or str(_field(clip, self.speaker_field))
            per_speaker[spk] = per_speaker.get(spk, 0.0) + clip.duration
        top = max(per_speaker.items(), key=lambda kv: (kv[1], kv[0])) if per_speaker else (None, 0.0)
        total = sum(got.values())
        self.report = {
            "classes": classes,
            "hours": self.total_sec / 3600.0,
            "hours_per_class": share / 3600.0,
            "effective_hours_per_class": {c: need[c] / 3600.0 for c in classes},
            "available_hours": {c: avail[c] / 3600.0 for c in classes},
            "available_hours_after_cap": {c: capped[c] / 3600.0 for c in classes},
            "tightest_feasible_cap_hours": {c: (None if v is None else v / 3600.0) for c, v in tightest.items()},
            "selected_hours": {c: got[c] / 3600.0 for c in classes},
            "selected_clips": {c: sum(1 for k in kept if class_of[k.file_id] == c) for c in classes},
            "selected_speakers": {c: len(speakers[c]) for c in classes},
            "top_speaker": {"id": top[0], "hours": top[1] / 3600.0, "share": (top[1] / total) if total else 0.0},
            "shortfall_classes": short,
            "on_shortfall": self.on_shortfall,
            "rank_by": dict(self.weights),
        }
        return kept


class FunctionRule(BaseRule):
    """A user rule function wrapped so that it reports like a built-in."""

    def __init__(self, func: Callable[..., list[ClipRecord]], name: str, **params: Any):
        super().__init__(**params)
        self.rule_name = name
        self.func = functools.partial(func, **params) if params else func

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        out = self.func(clips)
        if not isinstance(out, list) or not all(isinstance(c, ClipRecord) for c in out):
            raise ContractError(f"rule {self.rule_name}: must return a list of ClipRecord, got {type(out).__name__}")
        return out


class ChainRule(BaseRule):
    """Apply rules in order, recording per-rule counts, hours and which rule dropped each clip."""

    rule_name = "chain"

    def __init__(self, rules: Sequence[Rule]):
        super().__init__(rules=[repr(r) for r in rules])
        if not rules:
            raise ConfigError("rule chain: rules must be a non-empty list", path="rules")
        self.rules = list(rules)
        self.dropped_by: dict[str, str] = {}

    def rank_fields(self) -> tuple[str, ...]:
        fields: list[str] = []
        for rule in self.rules:
            for f in getattr(rule, "rank_fields", tuple)():
                if f not in fields:
                    fields.append(f)
        return tuple(fields)

    def __call__(self, clips: list[ClipRecord]) -> list[ClipRecord]:
        current = list(clips)
        steps = []
        self.dropped_by = {}
        for i, rule in enumerate(self.rules):
            name = getattr(rule, "rule_name", getattr(rule, "__name__", f"rule[{i}]"))
            before = current
            current = rule(before)
            kept_ids = {c.file_id for c in current}
            for c in before:
                if c.file_id not in kept_ids:
                    self.dropped_by[c.file_id] = name
            steps.append(
                {
                    "rule": name,
                    "params": getattr(rule, "params", {}),
                    "n_in": len(before),
                    "n_out": len(current),
                    "hours_in": total_hours(before),
                    "hours_out": total_hours(current),
                    "report": dict(getattr(rule, "report", {})),
                }
            )
        self.report = {"rules": steps}
        return current


# -- registry entries (factories) ------------------------------------------------------------


@SELECT_RULES.register("gate")
def gate(field: str, threshold: float, op: str = ">") -> BaseRule:
    return GateRule(field=field, threshold=threshold, op=op)


@SELECT_RULES.register("top_hours")
def top_hours(hours: float, rank_by: str | Sequence[str], descending: bool = True) -> BaseRule:
    return TopHoursRule(hours=hours, rank_by=rank_by, descending=descending)


@SELECT_RULES.register("duration_bounds")
def duration_bounds(min_sec: float | None = None, max_sec: float | None = None) -> BaseRule:
    return DurationBoundsRule(min_sec=min_sec, max_sec=max_sec)


@SELECT_RULES.register("per_speaker_cap")
def per_speaker_cap(n: int, rank_by: str | Sequence[str], descending: bool = True, by: str = "speaker") -> BaseRule:
    return PerSpeakerCapRule(n=n, rank_by=rank_by, descending=descending, by=by)


@SELECT_RULES.register("exclude_speakers")
def exclude_speakers(ids: Sequence[str] | None = None, csv: str | Path | None = None, by: str = "speaker") -> BaseRule:
    return ExcludeSpeakersRule(ids=ids, csv=csv, by=by)


exclude_speakers.path_params = ("csv",)  # type: ignore[attr-defined]


@SELECT_RULES.register("balanced_top_hours")
def balanced_top_hours(
    hours: float,
    rank_by: str | Mapping[str, float],
    balance_by: str = "gender",
    classes: Sequence[str] | None = None,
    cap_hours_per_speaker: float | None = None,
    speaker_field: str = "speaker",
    on_shortfall: str = "error",
    descending: bool = True,
) -> BaseRule:
    return BalancedTopHoursRule(
        hours=hours, rank_by=rank_by, balance_by=balance_by, classes=classes,
        cap_hours_per_speaker=cap_hours_per_speaker, speaker_field=speaker_field,
        on_shortfall=on_shortfall, descending=descending,
    )


@SELECT_RULES.register("chain")
def chain(rules: Sequence[Rule | Mapping[str, Any]], base_dir: str | Path | None = None) -> ChainRule:
    """A chain of rules; mappings are built with :func:`build_rule` (nested YAML chains)."""
    built = [build_rule(r, where=f"rules[{i}]", base_dir=base_dir) if isinstance(r, Mapping) else r for i, r in enumerate(rules)]
    return ChainRule(built)


# -- building from YAML ----------------------------------------------------------------------


def _is_rule_function(obj: Callable[..., Any]) -> bool:
    try:
        params = list(inspect.signature(obj).parameters)
    except (TypeError, ValueError):
        return False
    return bool(params) and params[0] == "clips"


def build_rule(spec: Mapping[str, Any], *, where: str = "rule", base_dir: str | Path | None = None) -> BaseRule:
    """Instantiate one ``{rule: <name>, ...params}`` entry; errors carry ``where`` as their path."""
    if not isinstance(spec, Mapping) or "rule" not in spec:
        raise ConfigError("expected a mapping {rule: <name>, ...params}", path=where)
    name = spec["rule"]
    params = {str(k): v for k, v in spec.items() if k != "rule"}
    try:
        target = SELECT_RULES.get(name)
    except RegistryError as exc:
        raise ConfigError(str(exc), path=f"{where}.rule") from None
    if not callable(target):
        raise ConfigError(f"rule {name!r} resolved to {target!r}, which is not callable", path=f"{where}.rule")
    for p in getattr(target, "path_params", ()):
        value = params.get(p)
        if isinstance(value, str):
            path = Path(value).expanduser()
            params[p] = str(path if path.is_absolute() or base_dir is None else Path(base_dir) / path)
    try:
        if _is_rule_function(target):
            inspect.signature(target).bind_partial(None, **params)  # unknown parameter names fail here
            return FunctionRule(target, str(name), **params)
        if target is chain:
            params.setdefault("base_dir", base_dir)
        rule = target(**params)
    except TypeError as exc:
        raise ConfigError(f"rule {name!r}: {exc}", path=where) from None
    except ConfigError as exc:
        message = str(exc).split(" (", 1)[0] if exc.path else str(exc)
        raise ConfigError(message, path=f"{where}.{exc.path}" if exc.path else where) from None
    if isinstance(rule, BaseRule):
        return rule
    if callable(rule):
        return FunctionRule(rule, str(name))
    raise ConfigError(f"rule {name!r} did not produce a callable rule", path=where)


def build_chain(specs: Sequence[Mapping[str, Any]], *, where: str = "filtering.rules", base_dir: str | Path | None = None) -> ChainRule:
    """The ordered ``filtering.rules`` list as one :class:`ChainRule`."""
    if not isinstance(specs, (list, tuple)) or not specs:
        raise ConfigError("expected a non-empty list of rules", path=where)
    return ChainRule([build_rule(spec, where=f"{where}[{i}]", base_dir=base_dir) for i, spec in enumerate(specs)])
