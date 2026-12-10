"""NISQA and NISQA-TTS through the predictor script of a NISQA checkout (``run_predict.py``, one subprocess per chunk).

Two registered labelers share this implementation; they differ in the weights
file they are pointed at and in the columns they read:

``nisqa``
    the multidimensional model (``nisqa.tar``): ``mos``, ``noise``,
    ``discontinuity``, ``coloration``, ``loudness`` (all on 1-5).
``nisqa_tts``
    the naturalness model (``nisqa_tts.tar``): ``mos``.

How it is called
    Exactly as the original labeling script did: a CSV with one column of
    absolute audio paths, then ::

        <python> -u <repo>/run_predict.py --mode predict_csv --pretrained_model <weights>
                 --csv_file <work>/input.csv --csv_deg degraded_path --data_dir ""
                 --output_dir <work> --bs <batch_size> --num_workers <num_workers>

    and ``<work>/NISQA_results.csv`` is read back (the input column plus
    ``mos_pred``, ``noi_pred``, ``dis_pred``, ``col_pred``, ``loud_pred``; the
    TTS weights write ``mos_pred`` only). NISQA decodes and resamples the
    files itself and picks CUDA when it is available to the subprocess.
    ``<work>`` is a fresh directory under the step directory for every call
    (two jobs can never read each other's CSV) and is removed afterwards,
    whatever happened.

Matching
    Result rows are matched to clips **by the path column, never by row
    order**. A clip without a row, or whose row holds an empty / non-finite
    value, is a per-clip failure (counted, gated by ``max_error_rate``). A row
    for a path that was not asked for, a duplicated path, a missing column, a
    missing results file or a non-zero exit status abort the run; the message
    carries the command and the tail of the subprocess's stderr.

Parameters (``labelers.<id>``)
    ``repo`` (required)
        A NISQA checkout (the directory holding ``run_predict.py``). Relative
        paths resolve against the preset directory, like every other path of
        the configuration.
    ``weights`` (required)
        The pretrained ``.tar`` file (``<repo>/weights/nisqa.tar``,
        ``<repo>/weights/nisqa_tts.tar``). An external file of the step: its
        checksum (a few MB, streamed) is part of the fingerprint, so swapping
        the file under the same path makes the step STALE.
    ``batch_size`` (64), ``num_workers`` (8)
        NISQA's ``--bs`` and ``--num_workers``; they do not change the scores.
    ``chunk`` (4096)
        Clips per subprocess call (= per checkpoint). Every call pays for
        starting Python and loading the model once.
    ``python`` (the running interpreter)
        Interpreter for the subprocess; it must be able to import what NISQA
        imports: torch, librosa, pandas, scipy, matplotlib, tqdm
        (``pip install 'autosqa[datagen,nisqa]'``).

``--device`` (``label run``)
    Reaches the subprocess as ``CUDA_VISIBLE_DEVICES``: ``cuda:N`` exports
    ``N`` (bare ``cuda`` exports ``0``), ``cpu`` exports an empty string (NISQA
    then runs on the CPU), no ``--device`` leaves the environment as it is.
    Anything else is refused: NISQA's predictor knows only CUDA and CPU.

Housekeeping
    A killed call leaves its ``nisqa_work_*`` directory behind (the cleanup
    runs in a ``finally``, which SIGKILL skips); ``setup()`` removes such
    directories before the first call and the summary counts them.
    ``nisqa_tts`` pointed at the multidimensional weights is refused when the
    results carry ``noi_pred``/``dis_pred``/... (and ``nisqa`` pointed at the
    TTS weights when they are missing): the two entries differ only in the
    weights, so the file is the one thing that can be mixed up.

``runner`` (constructor argument) replaces ``subprocess.run`` in unit tests.
"""

from __future__ import annotations

import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.registry import LABELERS
from autosqa.core.rundir import RunDir
from autosqa.datagen.labeling.base import BulkLabeler, ClipRef, format_ids

__all__ = ["PATH_COLUMN", "RESULTS_FILE", "NisqaLabeler", "NisqaTtsLabeler"]

#: File NISQA writes into ``--output_dir``.
RESULTS_FILE = "NISQA_results.csv"
#: Name of the one column of the input CSV (``--csv_deg``).
PATH_COLUMN = "degraded_path"
NISQA_URL = "https://github.com/gabrielmittag/NISQA"
_STDERR_TAIL = 20

Runner = Callable[..., Any]


def _tail(text: str | None, lines: int = _STDERR_TAIL) -> str:
    rows = (text or "").strip().splitlines()
    return "\n".join(rows[-lines:])


class _NisqaPredictor(BulkLabeler):
    """Shared implementation; subclasses set ``name``, ``provides`` and ``COLUMNS``."""

    impl_version = 1
    requires = frozenset({"audio:degraded"})
    config_keys = frozenset({"repo", "weights", "batch_size", "num_workers", "chunk", "python"})
    #: provided field -> column of ``NISQA_results.csv``
    COLUMNS: ClassVar[dict[str, str]] = {}
    #: Columns that reveal the OTHER model's weights (their presence is refused).
    FOREIGN_COLUMNS: ClassVar[tuple[str, ...]] = ()

    def __init__(self, run: RunDir, *, runner: Runner | None = None, **kwargs: Any):
        super().__init__(run, **kwargs)
        from autosqa.datagen.corpus.config import resolve_run_path

        self.runner: Runner = runner if runner is not None else subprocess.run
        self.repo: Path = resolve_run_path(run, self.require_param("repo", str), key=f"{self.config_section}.repo")
        self.weights: Path = resolve_run_path(run, self.require_param("weights", str), key=f"{self.config_section}.weights")
        self.model_batch = self._positive("batch_size", 64)
        self.num_workers = self._non_negative("num_workers", 8)
        self.batch_size = self._positive("chunk", 4096)  # records per label_all() call == per subprocess
        python = self.params.get("python", sys.executable)
        if not isinstance(python, str) or not python.strip():
            raise ConfigError(f"python must be an interpreter path, got {python!r}", path=f"{self.config_section}.python", source=str(run.run_yaml))
        self.python = python
        self._n_calls = 0
        self._n_stale_work = 0

    def _positive(self, key: str, default: int) -> int:
        value = self.params.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"{key} must be a positive integer, got {value!r}", path=f"{self.config_section}.{key}", source=str(self.rundir.run_yaml))
        return value

    def _non_negative(self, key: str, default: int) -> int:
        value = self.params.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigError(f"{key} must be a non-negative integer, got {value!r}", path=f"{self.config_section}.{key}", source=str(self.rundir.run_yaml))
        return value

    # -- Step hooks ----------------------------------------------------------------

    def external_files(self) -> dict[str, Path]:
        if not self.weights.is_file():
            raise self._weights_missing()
        return {"weights": self.weights}

    def _weights_missing(self) -> ConfigError:
        return ConfigError(
            f"NISQA weights not found: {self.weights}. The pretrained models ship with the NISQA repository "
            f"({NISQA_URL}, directory weights/: nisqa.tar for 'nisqa', nisqa_tts.tar for 'nisqa_tts')",
            path=f"{self.config_section}.weights",
            source=str(self.rundir.run_yaml),
        )

    def setup(self, cfg: dict, device: str | None) -> None:
        self.device = device
        source = str(self.rundir.run_yaml)
        if not (self.repo / "run_predict.py").is_file():
            raise ConfigError(
                f"no NISQA checkout at {self.repo} (run_predict.py not found). Get it with "
                f"'git clone {NISQA_URL} {self.repo}' (code: MIT; the weights under weights/ are CC BY-NC-SA 4.0) "
                "or point 'repo' at an existing checkout",
                path=f"{self.config_section}.repo",
                source=source,
            )
        if not self.weights.is_file():
            raise self._weights_missing()
        self._subprocess_env()  # refuse an unusable --device before any work
        stale = [p for p in self.step_dir.glob("nisqa_work_*") if p.is_dir()] if self.step_dir.is_dir() else []
        for path in stale:
            shutil.rmtree(path, ignore_errors=True)
        self._n_stale_work = len(stale)

    def _subprocess_env(self) -> dict[str, str]:
        """The subprocess environment: ``--device`` as ``CUDA_VISIBLE_DEVICES`` (see the module docstring)."""
        env = dict(os.environ)
        device = self.device
        if device is None:
            return env
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
            return env
        match = re.fullmatch(r"cuda(?::(\d+))?", device)
        if match is None:
            raise ContractError(
                f"step '{self.step_name}': --device {device!r} cannot be passed to the NISQA subprocess; use cpu, cuda or cuda:N "
                "(it becomes CUDA_VISIBLE_DEVICES)"
            )
        env["CUDA_VISIBLE_DEVICES"] = match.group(1) or "0"
        return env

    def extra_summary(self) -> list[tuple[str, Any]]:
        device = "as inherited" if self.device is None else f"{self.device} -> CUDA_VISIBLE_DEVICES={self._subprocess_env()['CUDA_VISIBLE_DEVICES']!r}"
        return [
            ("weights", str(self.weights)),
            ("subprocess calls", f"{self._n_calls} (chunk {self.batch_size}, --bs {self.model_batch}, --num_workers {self.num_workers})"),
            ("device", device),
            ("stale work directories removed", self._n_stale_work),
        ]

    # -- the call --------------------------------------------------------------------

    def command(self, csv_path: Path, work: Path) -> list[str]:
        """The predictor command line for one chunk (NISQA's own ``run_predict.py`` arguments, absolute paths)."""
        return [
            self.python,
            "-u",
            str(self.repo / "run_predict.py"),
            "--mode",
            "predict_csv",
            "--pretrained_model",
            str(self.weights),
            "--csv_file",
            str(csv_path),
            "--csv_deg",
            PATH_COLUMN,
            "--data_dir",
            "",
            "--output_dir",
            str(work),
            "--bs",
            str(self.model_batch),
            "--num_workers",
            str(self.num_workers),
        ]

    def label_all(self, clips: Sequence[ClipRef]) -> Mapping[str, Mapping[str, Any]]:
        by_path: dict[str, str] = {}
        for clip in clips:
            path = str(Path(clip.degraded).resolve())
            if path in by_path:
                raise ContractError(f"step '{self.step_name}': clips '{by_path[path]}' and '{clip.file_id}' name the same file {path}")
            by_path[path] = clip.file_id
        self.step_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="nisqa_work_", dir=self.step_dir))
        try:
            csv_path = work / "input.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([PATH_COLUMN])
                writer.writerows([path] for path in by_path)
            cmd = self.command(csv_path, work)
            self._n_calls += 1
            proc = self.runner(cmd, cwd=str(work), capture_output=True, text=True, check=False, env=self._subprocess_env())
            if proc.returncode != 0:
                raise ContractError(
                    f"step '{self.step_name}': the NISQA predictor exited with status {proc.returncode} on a chunk of "
                    f"{len(clips)} clip(s) (first: {clips[0].file_id}).\n  command: {' '.join(cmd)}\n"
                    f"  stderr (last {_STDERR_TAIL} lines):\n{_tail(proc.stderr) or _tail(proc.stdout) or '(no output)'}"
                )
            results = work / RESULTS_FILE
            if not results.is_file():
                raise ContractError(
                    f"step '{self.step_name}': the NISQA predictor exited with status 0 but wrote no {RESULTS_FILE}.\n"
                    f"  command: {' '.join(cmd)}\n  stderr (last {_STDERR_TAIL} lines):\n{_tail(proc.stderr) or '(empty)'}"
                )
            rows = self._read_results(results, by_path)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        out: dict[str, Mapping[str, Any]] = {}
        for fid in by_path.values():
            out[fid] = rows.get(fid) or self.failure(f"NISQA wrote no row for this clip in {RESULTS_FILE}")
        return out

    def _read_results(self, results: Path, by_path: Mapping[str, str]) -> dict[str, Mapping[str, Any]]:
        """``{file_id: fields}`` for every row of the results file, keyed through the path column."""
        with results.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = list(reader.fieldnames or [])
            foreign = [col for col in self.FOREIGN_COLUMNS if col in header]
            if foreign:
                raise ContractError(
                    f"step '{self.step_name}': {RESULTS_FILE} carries column(s) {foreign}, which the '{type(self).name}' model does not "
                    f"write -- these look like the weights of 'nisqa' (the multidimensional model), not of '{type(self).name}' "
                    f"({self.weights})"
                )
            needed = [PATH_COLUMN, *self.COLUMNS.values()]
            missing = [col for col in needed if col not in header]
            if missing:
                raise ContractError(
                    f"step '{self.step_name}': {RESULTS_FILE} lacks column(s) {missing} (it has {header}); "
                    f"labeler '{type(self).name}' reads {sorted(self.COLUMNS.values())} -- are these the right weights? ({self.weights.name})"
                )
            rows: dict[str, Mapping[str, Any]] = {}
            unknown: list[str] = []
            duplicated: list[str] = []
            for row in reader:
                fid = by_path.get(row[PATH_COLUMN])
                if fid is None:
                    unknown.append(str(row[PATH_COLUMN]))
                    continue
                if fid in rows:
                    duplicated.append(fid)
                    continue
                rows[fid] = self._fields(row)
        if unknown:
            raise ContractError(
                f"step '{self.step_name}': {RESULTS_FILE} holds {len(unknown)} row(s) for file(s) that were not asked for: {format_ids(unknown)}"
            )
        if duplicated:
            raise ContractError(f"step '{self.step_name}': {RESULTS_FILE} holds several rows for clip(s): {format_ids(sorted(set(duplicated)))}")
        return rows

    def _fields(self, row: Mapping[str, str]) -> Mapping[str, Any]:
        values: dict[str, float] = {}
        for field, column in self.COLUMNS.items():
            text = (row.get(column) or "").strip()
            try:
                value = float(text)
            except ValueError:
                return self.failure(f"NISQA column {column} holds {text!r}, not a number")
            if not math.isfinite(value):
                return self.failure(f"NISQA column {column} holds {text!r}")
            values[field] = value
        return values


@LABELERS.register("nisqa")
class NisqaLabeler(_NisqaPredictor):
    """NISQA multidimensional model: overall MOS plus noisiness, discontinuity, coloration and loudness."""

    name = "nisqa"
    provides: ClassVar[dict[str, str]] = {
        "mos": "scalar",
        "noise": "scalar",
        "discontinuity": "scalar",
        "coloration": "scalar",
        "loudness": "scalar",
    }
    COLUMNS: ClassVar[dict[str, str]] = {
        "mos": "mos_pred",
        "noise": "noi_pred",
        "discontinuity": "dis_pred",
        "coloration": "col_pred",
        "loudness": "loud_pred",
    }


@LABELERS.register("nisqa_tts")
class NisqaTtsLabeler(_NisqaPredictor):
    """NISQA-TTS: naturalness MOS of the clip."""

    name = "nisqa_tts"
    FOREIGN_COLUMNS: ClassVar[tuple[str, ...]] = ("noi_pred", "dis_pred", "col_pred", "loud_pred")
    provides: ClassVar[dict[str, str]] = {"mos": "scalar"}
    COLUMNS: ClassVar[dict[str, str]] = {"mos": "mos_pred"}
