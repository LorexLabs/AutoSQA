"""The three AudioSet-labelled noise sources: ``fsd50k``, ``esc50``, ``urbansound8k``.

Each reads its dataset's own label files and yields clips labelled with an
AudioSet ontology node: ``label`` = the node's full display name,
``label_id`` = the node id (mid), ``category`` = the ontology top level,
``group_id`` = the source recording (FSD50K uploader, ESC-50 ``src_file``,
UrbanSound8K ``fsID``), recorded in the catalog.

Shared keys of the ``noise_prep.pool`` section (read through the source context)::

    noise_prep:
      pool:
        ontology: noise/audioset_ontology.json               # relative to the RUN directory; `fetch` downloads it
        label_map: ../label_space/audioset_label_map.csv     # ESC-50 / UrbanSound8K native label -> node
        remove_branch_mids: ["/m/09x0r"]                     # drop a clip if ANY of its nodes lies under these
        sources:
          - {use: fsd50k, root: noise/FSD50K}                # labels/{dev,eval}.csv, metadata/*_clips_info_FSD50K.json, clips16k/<split>/<fname>.flac
          - {use: esc50, root: noise/ESC-50-master}          # meta/esc50.csv, audio/<filename> (native 44.1 kHz WAV)
          - {use: urbansound8k, root: noise/UrbanSound8K}    # UrbanSound8K.csv, clips16k/<stem>.flac

FSD50K is multi-label and ships the full ancestor chain of every clip, so its
label is the *deepest* node (ties by id) and the branch filter looks at every
node of the clip, not only the deepest one (a clip tagged "Bark" and "Speech"
is dropped). The number of dropped clips goes into the catalog summary (the
source's ``notes``). Everything else is an error naming the offenders: a
native ESC-50 or UrbanSound8K label missing from the label map, a label-map
row without a node, a clip carrying a node id that is not in the ontology,
an FSD50K clip without an entry (or without an uploader) in ``clips_info``.

``fetch()`` downloads a source into its root: FSD50K and UrbanSound8K from the
Hugging Face Hub (transcoded to 16 kHz mono FLAC, ``huggingface_hub`` and, for
UrbanSound8K, ``pyarrow`` required), ESC-50 as the GitHub tarball kept at its
native sample rate. Each default source is pinned to a fixed commit, so the
download cannot change under a run. Optional per-source keys ``repo``/``url``
with ``revision`` (a commit of that repo; ``null`` = its latest), ``workers`` and
``retries`` tune the download only.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from autosqa.core.config import resolve_path
from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.registry import NOISE_SOURCES
from autosqa.datagen.noise_prep.audioset import fetch as _fetch
from autosqa.datagen.noise_prep.audioset.label_spaces import load_ontology
from autosqa.datagen.noise_prep.audioset.ontology import Ontology
from autosqa.datagen.noise_prep.config import POOL_SECTION, check_unknown_keys, format_ids, require_key
from autosqa.datagen.noise_prep.types import NoiseClip, NoiseSourceBase, SourceContext

__all__ = ["Esc50Source", "Fsd50kSource", "UrbanSound8kSource", "read_label_map"]

LABEL_MAP_COLUMNS = ("source_dataset", "native_label", "ontology_node_id")
_ENTRY_KEYS = ("use", "name", "root", "repo", "url", "revision", "workers", "retries")


def read_label_map(path: Path) -> dict[tuple[str, str], str]:
    """``{(source_dataset, native_label): ontology_node_id}`` from the label map CSV."""
    if not path.is_file():
        raise ConfigError(f"label map not found: {path}", path=f"{POOL_SECTION}.label_map")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in LABEL_MAP_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ConfigError(f"label map {path} lacks column(s) {missing}", path=f"{POOL_SECTION}.label_map")
        out: dict[tuple[str, str], str] = {}
        for row_no, r in enumerate(reader, 2):
            key = (r["source_dataset"].strip(), r["native_label"].strip())
            node = (r["ontology_node_id"] or "").strip()
            if not node:
                raise ConfigError(
                    f"label map {path}: row {row_no} ({key[0]!r}, {key[1]!r}) has an empty ontology_node_id; "
                    "map the label to a node or remove the row",
                    path=f"{POOL_SECTION}.label_map",
                )
            out[key] = node
    return out


class _AudioSetSource(NoiseSourceBase):
    """Shared plumbing: ontology, branch removal, label map, download settings."""

    dataset: str = ""  # value of the label map's source_dataset column
    needs_label_map = False
    default_repo = ""
    default_revision: str | None = None  # the commit of default_repo that is downloaded

    def __init__(
        self,
        root: Path,
        *,
        ontology: Path,
        remove_branch_mids: list[str],
        label_map: Path | None = None,
        name: str | None = None,
        repo: str | None = None,
        revision: str | None = None,
        workers: int = 16,
        retries: int = 6,
    ):
        super().__init__(root, name=name)
        self.ontology_path = Path(ontology)
        self.remove_branch_mids = list(remove_branch_mids)
        self.label_map_path = Path(label_map) if label_map is not None else None
        self.repo = repo or self.default_repo
        # the pinned commit belongs to the default repo; another repo is taken at `revision` (or its latest)
        self.revision = revision if (revision is not None or repo is not None) else self.default_revision
        self.workers = workers
        self.retries = retries
        self._ontology: Ontology | None = None
        self.dropped = 0

    @classmethod
    def from_config(cls, entry: Mapping[str, Any], ctx: SourceContext) -> _AudioSetSource:
        check_unknown_keys(entry, _ENTRY_KEYS, where=ctx.where)
        section = ctx.section
        ontology_value = require_key(section, "ontology", where=POOL_SECTION, type_=str)
        # a downloaded asset: lives with the run, like the source roots
        ontology = resolve_path(ontology_value, ctx.run_dir, key=f"{POOL_SECTION}.ontology")
        mids = require_key(section, "remove_branch_mids", where=POOL_SECTION, type_=list)
        if not all(isinstance(m, str) and m for m in mids):
            raise ConfigError("expected a list of ontology node ids", path=f"{POOL_SECTION}.remove_branch_mids")
        label_map = None
        if cls.needs_label_map:
            label_map = ctx.config_path(require_key(section, "label_map", where=POOL_SECTION, type_=str), "label_map")
        kwargs: dict[str, Any] = {}
        for key in ("name", "repo", "url", "revision"):
            if entry.get(key) is not None:
                if not isinstance(entry[key], str) or not entry[key]:
                    raise ConfigError("must be a non-empty string", path=f"{ctx.where}.{key}")
                kwargs["repo" if key == "url" else key] = entry[key]
        for key in ("workers", "retries"):
            if entry.get(key) is not None:
                if not isinstance(entry[key], int) or isinstance(entry[key], bool) or entry[key] < 1:
                    raise ConfigError("must be a positive integer", path=f"{ctx.where}.{key}")
                kwargs[key] = entry[key]
        return cls(ctx.resolve_root(entry), ontology=ontology, remove_branch_mids=mids, label_map=label_map, **kwargs)

    @property
    def ontology(self) -> Ontology:
        if self._ontology is None:
            if not self.ontology_path.is_file():
                raise ConfigError(
                    f"ontology file not found: {self.ontology_path} (run 'autosqa datagen noise fetch' to download the "
                    "pinned AudioSet ontology)",
                    path=f"{POOL_SECTION}.ontology",
                )
            self._ontology = load_ontology(self.ontology_path)
        return self._ontology

    def _label_map(self) -> dict[tuple[str, str], str]:
        assert self.label_map_path is not None
        return read_label_map(self.label_map_path)

    def _require(self, rel: str) -> Path:
        path = self.root / rel
        if not path.is_file():
            raise ContractError(
                f"noise source '{self.name}': {path} not found (run 'autosqa datagen noise fetch' or place the dataset under {self.root})"
            )
        return path

    def external_files(self) -> dict[str, Path]:
        out = {"ontology": self.ontology_path}
        if self.label_map_path is not None:
            out["label_map"] = self.label_map_path
        for rel in self.metadata_files():
            out[rel] = self.root / rel
        return out

    def metadata_files(self) -> tuple[str, ...]:
        return ()

    def _rows(self) -> list[dict[str, Any]]:
        """Raw rows ``{clip_id, path, group_id, mids: [...], extra}`` before the branch filter."""
        raise NotImplementedError

    def clips(self) -> Iterator[NoiseClip]:
        ont = self.ontology
        removed = ont.descendants(self.remove_branch_mids)
        rows = self._rows()
        unknown = [f"{r['clip_id']} ({m})" for r in rows for m in r["mids"] if m not in ont]
        if unknown:
            raise ContractError(
                f"noise source '{self.name}': {len(unknown)} (clip, node id) pair(s) name a node that is not in the "
                f"ontology {self.ontology_path}: {format_ids(unknown)}"
            )
        no_node = [r["clip_id"] for r in rows if not r["mids"]]
        if no_node:
            raise ContractError(
                f"noise source '{self.name}': {len(no_node)} clip(s) carry no ontology node: {format_ids(no_node)}"
            )
        kept = []
        for r in rows:
            if any(m in removed for m in r["mids"]):
                continue
            kept.append(r)
        self.dropped = len(rows) - len(kept)
        self.notes = [
            f"{len(rows)} clips read; {self.dropped} dropped under removed branch(es) "
            f"{self.remove_branch_mids} ({len(removed)} nodes) -> {len(kept)} kept"
        ]
        for r in kept:
            node = ont.deepest(r["mids"])
            assert node is not None
            mids = list(r["mids"])
            anc: set[str] = set()
            for m in mids:
                anc |= ont.ancestors(m)
            leaves = [m for m in mids if m not in anc]  # leaf-only reduction of a multi-label clip
            extra = dict(r.get("extra") or {})
            extra.update({"all_mids": leaves, "n_sources": len(leaves)})
            yield NoiseClip(
                clip_id=r["clip_id"],
                path=r["path"],
                label=ont.name(node),
                category=ont.top_level(node),
                group_id=r["group_id"],
                label_id=node,
                extra=extra,
            )

    def _mapped_rows(self, native_rows: list[tuple[str, str, str, str, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Apply the label map to ``(clip_id, path, group_id, native_label, extra)`` rows."""
        lmap = self._label_map()
        unmapped: dict[str, list[str]] = {}
        out = []
        for clip_id, path, group_id, native, extra in native_rows:
            node = lmap.get((self.dataset, native))
            if node is None:
                unmapped.setdefault(native, []).append(clip_id)
                continue
            out.append({"clip_id": clip_id, "path": path, "group_id": group_id, "mids": [node], "extra": {**extra, "native_label": native}})
        if unmapped:
            detail = "; ".join(f"{k!r} ({len(v)} clips, e.g. {format_ids(v, 3)})" for k, v in sorted(unmapped.items()))
            raise ContractError(
                f"noise source '{self.name}': {sum(len(v) for v in unmapped.values())} clip(s) have native labels "
                f"missing from the label map {self.label_map_path}: {detail}"
            )
        return out


@NOISE_SOURCES.register("fsd50k")
class Fsd50kSource(_AudioSetSource):
    """FSD50K (Fonseca et al.): labels are AudioSet mids; the deepest node is the label."""

    name = "fsd50k"
    dataset = "FSD50K"
    #: Printed in the datasheet (autosqa datagen report).
    licence = "CC BY 4.0 as a whole; per-clip CC0 / CC BY 3.0 / CC BY-NC 3.0 / CC Sampling+ 1.0 (clips_info files)"
    default_repo = "Fhrozen/FSD50k"
    default_revision = "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b"
    SPLITS = (("dev", "labels/dev.csv"), ("eval", "labels/eval.csv"))

    def metadata_files(self) -> tuple[str, ...]:
        return ("labels/dev.csv", "labels/eval.csv", "metadata/dev_clips_info_FSD50K.json", "metadata/eval_clips_info_FSD50K.json")

    def _rows(self) -> list[dict[str, Any]]:
        uploader: dict[str, str] = {}
        no_uploader: list[str] = []
        for split in ("dev", "eval"):
            info = json.loads(self._require(f"metadata/{split}_clips_info_FSD50K.json").read_text(encoding="utf-8"))
            for fname, meta in info.items():
                who = (meta or {}).get("uploader") if isinstance(meta, dict) else None
                if not isinstance(who, str) or not who.strip():
                    no_uploader.append(f"{split}/{fname}")
                    continue
                uploader[str(fname)] = who.strip()
        rows = []
        no_info: list[str] = []
        for split, rel in self.SPLITS:
            with self._require(rel).open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    fname, mids = r["fname"], [m for m in r["mids"].split(",") if m]
                    if fname not in uploader:
                        no_info.append(f"{split}/{fname}")
                    rows.append(
                        {
                            "clip_id": f"FSD50K/{split}/{fname}",
                            "path": f"clips16k/{split}/{fname}.flac",
                            "group_id": f"FSD50K:{uploader.get(fname)}",
                            "mids": mids,
                            "extra": {"fsd50k_split": split},
                        }
                    )
        if no_info:
            raise ContractError(
                f"noise source '{self.name}': {len(no_info)} clip(s) have no entry with an uploader in "
                f"metadata/{{dev,eval}}_clips_info_FSD50K.json, so their recording group is unknown "
                f"({len(no_uploader)} clips_info entries lack an uploader): {format_ids(no_info)}"
            )
        return rows

    def fetch(self) -> None:
        _fetch.fetch_ontology(self.ontology_path)
        _fetch.fetch_fsd50k(self.root, repo=self.repo, revision=self.revision, workers=self.workers, retries=self.retries)


@NOISE_SOURCES.register("esc50")
class Esc50Source(_AudioSetSource):
    """ESC-50 (Piczak): 2,000 clips in 50 classes, mapped to AudioSet nodes through the label map.

    Kept at its native 44.1 kHz WAV under ``audio/`` (the injection step resamples).
    """

    name = "esc50"
    dataset = "ESC-50"
    #: Printed in the datasheet (autosqa datagen report).
    licence = "CC BY-NC 3.0 as a whole (its ESC-10 subset CC BY 3.0)"
    needs_label_map = True
    default_repo = "https://github.com/karolpiczak/ESC-50/archive/{revision}.tar.gz"
    default_revision = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"

    def metadata_files(self) -> tuple[str, ...]:
        return ("meta/esc50.csv",)

    def _rows(self) -> list[dict[str, Any]]:
        native = []
        with self._require("meta/esc50.csv").open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                stem = Path(r["filename"]).stem
                native.append((f"ESC-50/{stem}", f"audio/{r['filename']}", f"ESC-50:{r['src_file']}", r["category"], {}))
        return self._mapped_rows(native)

    def fetch(self) -> None:
        _fetch.fetch_ontology(self.ontology_path)
        url = self.repo.format(revision=self.revision or "master")
        _fetch.fetch_esc50(self.root, url=url, retries=self.retries)


@NOISE_SOURCES.register("urbansound8k")
class UrbanSound8kSource(_AudioSetSource):
    """UrbanSound8K (Salamon et al.): 8,732 slices in 10 classes, mapped through the label map."""

    name = "urbansound8k"
    dataset = "UrbanSound8K"
    #: Printed in the datasheet (autosqa datagen report).
    licence = "CC BY-NC 3.0"
    needs_label_map = True
    default_repo = "danavery/urbansound8K"
    default_revision = "8aa9177a0c5a6949ee4ee4b7fcabb01dfd4ae466"

    def metadata_files(self) -> tuple[str, ...]:
        return ("UrbanSound8K.csv",)

    def _rows(self) -> list[dict[str, Any]]:
        native = []
        with self._require("UrbanSound8K.csv").open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                stem = Path(r["slice_file_name"]).stem
                native.append((f"US8K/{stem}", f"clips16k/{stem}.flac", f"US8K:{r['fsID']}", r["class"], {}))
        return self._mapped_rows(native)

    def fetch(self) -> None:
        _fetch.fetch_ontology(self.ontology_path)
        _fetch.fetch_urbansound8k(self.root, repo=self.repo, revision=self.revision, retries=self.retries)


