"""``corpus.fetch@<CODE>``: materialise the audio of a manifest and verify every file opens.

Input: ``manifests/<CODE>.json`` (an external file, so a changed manifest makes
the step STALE). In ``setup()`` the corpus source downloads whatever is missing
under ``audio_root`` (``local_dir`` refuses if anything is missing: it cannot
download). Then every clip is opened with ``soundfile`` and its header
duration compared with the manifest's ``duration``; the output record carries
the probed duration, sample rate and channel count.

Gates (package defaults, all zero-tolerance):

* a clip whose file is still missing or unreadable after the fetch -- error
  listing the ids;
* a clip whose probed duration differs from the manifest by more than
  :attr:`CorpusFetchStep.duration_tolerance_sec` (0.05 s) -- counted, printed
  and an error when the count is not zero. The manifest is the contract; a
  wrong duration there would silently shift the sampling plan.

The corpus's ``audio_root`` (``corpora.<CODE>.audio_root`` in ``run.yaml``)
must equal the manifest's ``audio_root`` once both are resolved (a relative
manifest ``audio_root`` is taken from the manifest's own directory): the
manifest says where its paths are relative to, the configuration says where
the source may write, and later stages must agree on one location.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from autosqa.core.errors import ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.rundir import RunDir
from autosqa.core.step import Step
from autosqa.datagen.corpus.config import CorpusConfig, corpus_config_for_run
from autosqa.datagen.corpus.manifest import ClipRecord, Manifest, format_id_list, read_manifest
from autosqa.datagen.corpus.report import print_summary
from autosqa.datagen.corpus.scan import final_manifest_path
from autosqa.datagen.corpus.sources.base import CorpusSource, get_source

__all__ = ["CorpusFetchStep"]


class CorpusFetchStep(Step):
    """Fetch (if the source can) and verify the audio of ``manifests/<CODE>.json``."""

    name = "corpus.fetch"
    impl_version = 1
    config_section = None  # set per instance: corpora.<CODE>
    inputs = ()
    batch_size = 1000
    #: Probed header duration may differ from the manifest by at most this many seconds.
    duration_tolerance_sec: ClassVar[float] = 0.05

    def __init__(self, run: RunDir, *, instance_id: str | None = None, corpus: CorpusConfig | None = None):
        super().__init__(run, instance_id=instance_id)
        if not instance_id:
            raise ContractError("corpus.fetch needs the corpus code as its instance id (corpus.fetch@<CODE>)")
        self.corpus = corpus if corpus is not None else corpus_config_for_run(run, instance_id)
        if self.corpus.code != instance_id:
            raise ContractError(f"corpus.fetch@{instance_id} was given the configuration of corpus '{self.corpus.code}'")
        self.config_section = f"corpora.{self.corpus.code}"
        self.source: CorpusSource = get_source(self.corpus.source)
        self.source.validate(self.corpus)
        self.manifest_path = final_manifest_path(run, self.corpus.code)
        self._manifest: Manifest | None = None
        self._n_fetched = 0

    def external_files(self) -> dict[str, Path]:
        if not self.manifest_path.is_file():
            raise ContractError(
                f"corpus.fetch@{self.corpus.code}: {self.manifest_path} does not exist; run 'datagen corpus scan' "
                "(and 'datagen filter select' when the corpus has a filtering block), or place a manifest there"
            )
        return {"manifest": self.manifest_path}

    def _load_manifest(self) -> Manifest:
        if self._manifest is None:
            if not self.manifest_path.is_file():
                raise ContractError(
                    f"corpus.fetch@{self.corpus.code}: {self.manifest_path} does not exist; run 'datagen corpus scan' "
                    "(and 'datagen filter select' when the corpus has a filtering block), or place a manifest there"
                )
            manifest = read_manifest(self.manifest_path)
            if manifest.code != self.corpus.code:
                raise ContractError(f"{self.manifest_path} describes corpus '{manifest.code}', not '{self.corpus.code}'")
            root = manifest.resolve_root(self.manifest_path.parent)
            if root.resolve() != self.corpus.audio_root.resolve():
                raise ContractError(
                    f"corpus.fetch@{self.corpus.code}: the manifest's audio_root ({manifest.audio_root}) is not the "
                    f"corpus file's audio_root ({self.corpus.audio_root}); edit one of them so that every stage "
                    "reads the audio from the same place"
                )
            self._manifest = manifest
        return self._manifest

    def iter_inputs(self) -> Iterator[dict]:
        for clip in self._load_manifest().clips:
            row = clip.flat()
            yield {**row, "_hash": record_hash(row)}

    def setup(self, cfg: dict, device: str | None) -> None:
        manifest = self._load_manifest()
        missing = [clip for clip in manifest.clips if not self._audio_path(clip).is_file()]
        self._n_fetched = len(missing)
        if missing:
            self.source.fetch(self.corpus, missing)

    def _audio_path(self, clip: ClipRecord) -> Path:
        path = Path(clip.audio_path)
        return path if path.is_absolute() else self.corpus.audio_root / path

    def process(self, batch: list[dict]) -> list[dict]:
        import soundfile as sf

        outputs = []
        failures: list[str] = []
        for rec in batch:
            clip = ClipRecord.from_flat(rec)
            path = self._audio_path(clip)
            try:
                info = sf.info(str(path))
            except Exception as exc:  # missing or unreadable
                failures.append(f"{clip.file_id} ({path}: {exc})")
                continue
            probed = info.frames / float(info.samplerate)
            outputs.append(
                {
                    "file_id": clip.file_id,
                    "audio_path": clip.audio_path,
                    "duration": clip.duration,
                    "probed_duration": probed,
                    "sample_rate": int(info.samplerate),
                    "channels": int(info.channels),
                    "duration_mismatch": abs(probed - clip.duration) > self.duration_tolerance_sec,
                }
            )
        if failures:
            raise ContractError(
                f"corpus.fetch@{self.corpus.code}: {len(failures)} clip(s) missing or unreadable after the fetch: "
                f"{format_id_list(failures)}"
            )
        return outputs

    def finalize(self, records: list[dict]) -> None:
        mismatched = [r["file_id"] for r in records if r["duration_mismatch"]]
        rates = sorted({r["sample_rate"] for r in records})
        channels = sorted({r["channels"] for r in records})
        print_summary(
            f"corpus.fetch@{self.corpus.code}",
            [
                ("manifest", str(self.manifest_path)),
                ("records in / out", f"{len(records)} / {len(records)}"),
                ("stale progress rows ignored", self.n_stale_ignored),
                ("fetched this run", self._n_fetched),
                ("sample rates seen", rates),
                ("channels seen", channels),
                ("duration mismatches", f"{len(mismatched)} (tolerance {self.duration_tolerance_sec} s, allowed 0)"),
            ],
        )
        if mismatched:
            raise ContractError(
                f"corpus.fetch@{self.corpus.code}: {len(mismatched)} clip(s) whose audio duration differs from the "
                f"manifest by more than {self.duration_tolerance_sec} s: {format_id_list(mismatched)}"
            )
