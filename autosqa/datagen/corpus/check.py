"""``datagen corpus check``: preflight before any audio is touched.

For a run directory it resolves every dimension's ``source`` against what the
corpora can provide:

* ``manifest.<col>`` -- the column must exist in ``manifests/<CODE>.json`` of
  every corpus with a non-missing value on a fraction of the clips at least
  equal to the dimension's threshold: 1.0 unless the dimension declares
  ``allow_missing: true`` (then any coverage passes and it is printed). A
  dimension with a closed label list (``params.labels``) must also see only
  those labels in the column;
* ``<labeler>.<field>`` -- checked by the labeling stage's own preflight. A
  callback can be plugged in through ``labeler_check`` (it receives the
  dimension specs and the manifests and returns problem strings); without one
  the producers are listed as "not checked here".

The result is a :class:`CheckReport`; the command prints it and exits 1 on
any problem.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from autosqa.core.errors import ContractError
from autosqa.core.rundir import RunDir
from autosqa.datagen.corpus.config import corpus_configs_for_run, resolve_run_path
from autosqa.datagen.corpus.manifest import Manifest, format_id_list, read_manifest
from autosqa.datagen.corpus.scan import final_manifest_path
from autosqa.dimensions import DimensionSpec, is_missing, load_dimensions

__all__ = ["CheckReport", "LabelerCheck", "check_run"]

LabelerCheck = Callable[[Sequence[DimensionSpec], Sequence[Manifest]], Sequence[str]]


@dataclass
class CheckReport:
    lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def render(self) -> str:
        out = list(self.lines)
        if self.problems:
            out.append(f"PROBLEMS ({len(self.problems)}):")
            out.extend(f"  - {p}" for p in self.problems)
        else:
            out.append("OK: every dimension source is resolvable from the manifests")
        return "\n".join(out)


def check_run(run: RunDir, *, labeler_check: LabelerCheck | None = None) -> CheckReport:
    report = CheckReport()
    dims = load_dimensions(resolve_run_path(run, run.config.require("dimensions", str), key="dimensions"))
    configs = corpus_configs_for_run(run)

    manifests: list[Manifest] = []
    for cfg in configs:
        path = final_manifest_path(run, cfg.code)
        if not path.is_file():
            what = "datagen corpus scan" + (" + datagen filter select" if cfg.filtering else "")
            report.problems.append(f"{cfg.code}: manifest {path} does not exist (run '{what}')")
            continue
        try:
            manifest = read_manifest(path)
        except ContractError as exc:
            report.problems.append(f"{cfg.code}: {exc}")
            continue
        if manifest.code != cfg.code:
            report.problems.append(f"{cfg.code}: {path} describes corpus '{manifest.code}'")
            continue
        if manifest.language != cfg.language:
            report.problems.append(
                f"{cfg.code}: manifest language '{manifest.language}' differs from the corpus file's '{cfg.language}'"
            )
        manifests.append(manifest)
        report.lines.append(f"{cfg.code}: {len(manifest.clips)} clips, {manifest.hours:.2f} h ({path.name})")

    manifest_dims = [d for d in dims if d.producer == "manifest"]
    other = sorted({str(d.producer) for d in dims if d.producer not in (None, "manifest")})
    for spec in manifest_dims:
        col = spec.source_field or ""
        threshold = 0.0 if spec.params.get("allow_missing") is True else 1.0
        labels = spec.params.get("labels")
        for manifest in manifests:
            n = len(manifest.clips)
            present = [c for c in manifest.clips if not is_missing(c.meta.get(col))]
            coverage = len(present) / n if n else 0.0
            status = "ok" if coverage >= threshold else "FAIL"
            report.lines.append(
                f"{manifest.code}: dimension '{spec.name}' <- manifest.{col}: coverage {coverage:.4f} "
                f"({len(present)}/{n}), required >= {threshold:g} [{status}]"
            )
            if coverage < threshold:
                missing_ids = [c.file_id for c in manifest.clips if is_missing(c.meta.get(col))]
                report.problems.append(
                    f"{manifest.code}: manifest column '{col}' (dimension '{spec.name}') is missing on "
                    f"{len(missing_ids)} clip(s): {format_id_list(missing_ids)}"
                )
            if isinstance(labels, list):
                bad = [f"{c.file_id}={c.meta[col]!r}" for c in present if c.meta[col] not in labels]
                if bad:
                    report.problems.append(
                        f"{manifest.code}: manifest column '{col}' has values outside the labels {labels} of "
                        f"dimension '{spec.name}' on {len(bad)} clip(s): {format_id_list(bad)}"
                    )
    if other:
        if labeler_check is not None:
            report.problems.extend(labeler_check(dims, manifests))
            report.lines.append(f"labeler producers {other}: checked by the labeling preflight")
        else:
            report.lines.append(
                f"labeler producers {other}: not checked here (the labeling stage verifies its own requirements)"
            )
    return report
