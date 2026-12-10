"""A corpus source that builds its manifest from a CSV of clips, without reading any audio.

Use it when the ids and durations of a corpus are known in advance: the corpus can then be scanned,
scored by labelers that need no audio, and filtered before its audio exists. Corpus file::

    code: MYC
    language: en
    source: ./clip_table.py:ClipTable     # relative to the corpus file
    clips_csv: clips.csv                  # columns file_id, duration; every other column goes into meta
    audio_root: /data/myc                 # where the audio will be; it need not exist when scanning
    audio: {sample_rate: 16000, mono: true}

The audio of clip ``<file_id>`` is expected at ``<audio_root>/<file_id>.flac``. ``corpus fetch`` checks
that every selected file is there (this source cannot download; add a ``fetch()`` method that does).
"""

from __future__ import annotations

import csv

from autosqa.core.errors import ContractError
from autosqa.datagen.corpus.manifest import ClipRecord, format_id_list
from autosqa.datagen.corpus.sources.base import CorpusSource


class ClipTable(CorpusSource):
    name = "clip_table"
    option_keys = frozenset({"clips_csv"})
    required_options = frozenset({"clips_csv"})
    needs_audio_root = False  # the scan reads only the CSV

    def external_files(self, cfg):
        # Declared, so editing the CSV makes the scan STALE.
        return {"clips_csv": cfg.resolve(cfg.option("clips_csv"), "clips_csv")}

    def scan(self, cfg):
        path = self.external_files(cfg)["clips_csv"]
        clips, bad = [], []
        with open(path, newline="", encoding="utf-8") as fh:
            for row_no, row in enumerate(csv.DictReader(fh), 2):
                try:
                    file_id, duration = row.pop("file_id"), float(row.pop("duration"))
                except (KeyError, TypeError, ValueError) as exc:
                    bad.append(f"row {row_no} ({exc!r})")
                    continue
                if not file_id or not duration > 0:
                    bad.append(f"row {row_no} (empty file_id or non-positive duration)")
                    continue
                clips.append(ClipRecord(file_id=file_id, audio_path=f"{file_id}.flac", duration=duration, meta=row))
        if bad:
            raise ContractError(f"{path}: {len(bad)} unusable row(s): {format_id_list(bad)}")
        self.note(f"{len(clips)} clip(s) read from {path.name}; no audio was opened")
        yield from clips
