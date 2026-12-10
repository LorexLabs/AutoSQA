"""Downloading the AudioSet-labelled sources (network only; called by ``autosqa datagen noise fetch``).

* FSD50K: metadata files and every clip from the Hugging Face dataset repo,
  each clip streamed straight into a 16 kHz mono FLAC (``huggingface_hub``).
* UrbanSound8K: the metadata CSV and the parquet shards from the Hugging Face
  dataset repo, decoded shard by shard into 16 kHz mono FLAC (``huggingface_hub``,
  ``pyarrow``).
* ESC-50: the GitHub tarball, extracted into the root at its native 44.1 kHz.
* The AudioSet ontology (``ontology.json``, Gemmeke et al. 2017, CC BY-SA 4.0):
  the file of a pinned commit of https://github.com/audioset/ontology, checked
  against a pinned SHA-256. It is not shipped with this package.

Everything is idempotent: an existing output file is skipped, so a re-run only
fills gaps. Transcoding is storage-only (the injection step downmixes and
resamples at mix time anyway); clips stay whole.
"""

from __future__ import annotations

import io
import os
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

from autosqa.core.errors import ContractError

__all__ = [
    "ONTOLOGY_SHA256",
    "ONTOLOGY_URL",
    "fetch_esc50",
    "fetch_fsd50k",
    "fetch_ontology",
    "fetch_urbansound8k",
    "transcode_to_flac",
]

FSD50K_META = (
    "labels/dev.csv",
    "labels/eval.csv",
    "labels/vocabulary.csv",
    "metadata/dev_clips_info_FSD50K.json",
    "metadata/eval_clips_info_FSD50K.json",
    "metadata/class_info_FSD50K.json",
)
#: The last commit of github.com/audioset/ontology (2017-03-08) and the SHA-256 of its ontology.json.
ONTOLOGY_COMMIT = "d417d32bf59c711abb5910fd2f76a0eb44697991"
ONTOLOGY_URL = f"https://raw.githubusercontent.com/audioset/ontology/{ONTOLOGY_COMMIT}/ontology.json"
ONTOLOGY_SHA256 = "9c685f4403eecc3ca9be37fd7285cf212feaaea6ff7229d3e7ca89e0d1f2d15d"
TARGET_SR = 16000


def transcode_to_flac(src: str | Path | bytes, out_path: str | Path, target_sr: int = TARGET_SR, mono: bool = True) -> float:
    """Decode ``src`` (path or bytes), downmix + resample, write FLAC atomically. Returns the duration."""
    data, sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src), dtype="float32", always_2d=True)
    if mono and data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    data = data[:, 0]
    if sr != target_sr:
        import soxr

        data = soxr.resample(data, sr, target_sr)
        sr = target_sr
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1.0:  # guard: resampling can overshoot [-1, 1]
        data = data / peak
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")  # atomic: a killed job never leaves a half file
    sf.write(str(tmp), data, sr, format="FLAC", subtype="PCM_16")
    os.replace(tmp, out_path)
    return len(data) / float(sr)


def _headers() -> dict[str, str]:
    """Authenticated requests get higher Hugging Face rate limits when a token is available."""
    headers = {"User-Agent": "autosqa-noise-fetch/1.0"}
    try:
        from huggingface_hub import get_token

        token = get_token()
    except ImportError:
        token = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _hf_hub():
    """``huggingface_hub``, or an error that says how to install it."""
    from autosqa.datagen.distortion.base import require_backend

    return require_backend("huggingface_hub", needed_by="downloading FSD50K and UrbanSound8K", extra="hf")


#: HTTP statuses that will not change on retry.
_PERMANENT = frozenset({400, 401, 403, 404, 410})
#: Statuses that mean "slow down": wait what the server asks for (or a long default) before retrying.
_THROTTLED = frozenset({429, 503})
#: Longest single wait on a throttled request, in seconds.
MAX_THROTTLE_WAIT = 900.0


def _retry_after(exc: urllib.error.HTTPError, attempt: int) -> float:
    """Seconds to wait after a throttled response: ``Retry-After`` when given, else 60 s, 120 s, ..."""
    value = exc.headers.get("Retry-After") if exc.headers is not None else None
    try:
        wait = float(value) if value is not None else 60.0 * (attempt + 1)
    except ValueError:  # an HTTP date instead of seconds
        wait = 60.0 * (attempt + 1)
    return max(1.0, min(wait, MAX_THROTTLE_WAIT))


def _get(url: str, retries: int, timeout: int = 120) -> bytes:
    """GET ``url`` with retries.

    A rate-limit answer (429 / 503) waits for ``Retry-After`` (or 60 s, 120 s, ...) instead of the
    short exponential backoff used for connection errors: a download of the AutoSQA-1k noise pool lost 110
    FSD50K clips because Hugging Face throttled 16 parallel requests about every 5,000 files for
    longer than a one-minute backoff. A permanent error (400/401/403/404/410) is not retried.
    """
    last: Exception | None = None
    headers = _headers()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in _PERMANENT:
                break
            if attempt + 1 < retries:
                time.sleep(_retry_after(exc, attempt) if exc.code in _THROTTLED else min(2**attempt, 30))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:  # transient network trouble
            last = exc
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 30))
    raise ContractError(f"GET failed after {attempt + 1} attempt(s): {url} ({last})")


def fetch_ontology(out: str | Path, url: str = ONTOLOGY_URL, sha256: str = ONTOLOGY_SHA256, retries: int = 6) -> None:
    """Download the pinned ``ontology.json`` to ``out`` and check its SHA-256.

    An existing file is kept only if it has the pinned checksum; any other file at
    ``out`` is an error (remove it, or point ``noise_prep.pool.ontology`` at
    another path). A download with the wrong checksum is never written.
    """
    import hashlib

    out = Path(out)
    if out.exists():
        found = hashlib.sha256(out.read_bytes()).hexdigest()
        if found != sha256:
            raise ContractError(
                f"{out} exists but is not the pinned AudioSet ontology (sha256 {found[:12]}, expected {sha256[:12]}); "
                "remove it to download the pinned file, or point noise_prep.pool.ontology at another path"
            )
        print(f"[ontology] exists (sha256 ok) -> {out}")
        return
    data = _get(url, retries)
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ContractError(f"downloaded {url} has sha256 {found[:12]}, expected {sha256[:12]}; nothing written")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    print(f"[ontology] -> {out} (AudioSet ontology, CC BY-SA 4.0, commit {ONTOLOGY_COMMIT[:12]})")


def fetch_fsd50k(root: str | Path, *, repo: str, revision: str | None = None, workers: int, retries: int) -> None:
    hub = _hf_hub()
    hf_hub_download, hf_hub_url = hub.hf_hub_download, hub.hf_hub_url

    root = Path(root)
    for rel in FSD50K_META:
        dst = root / rel
        if dst.exists():
            continue
        src = hf_hub_download(repo, rel, repo_type="dataset", revision=revision)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(src).read_bytes())
    print(f"[fsd50k] metadata ready under {root}")

    import csv

    todo = []
    for split, rel in (("dev", "labels/dev.csv"), ("eval", "labels/eval.csv")):
        with (root / rel).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out = root / "clips16k" / split / f"{row['fname']}.flac"
                if not out.exists():
                    todo.append((f"clips/{split}/{row['fname']}.wav", out))
    print(f"[fsd50k] {len(todo)} clips to fetch (existing skipped)")
    if not todo:
        return

    def work(item: tuple[str, Path]) -> None:
        rel, out = item
        transcode_to_flac(_get(hf_hub_url(repo, rel, repo_type="dataset", revision=revision), retries), out)

    fails: list[tuple[str, str]] = []
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, it): it for it in todo}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                fails.append((futures[fut][0], repr(exc)))
            done += 1
            if done % 2000 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"[fsd50k] {done}/{len(todo)}  {rate:.1f} clips/s  fails={len(fails)}", flush=True)
    print(f"[fsd50k] done: {done - len(fails)} ok, {len(fails)} failed")
    if fails:
        report = root / "fetch_failures.tsv"
        report.write_text("".join(f"{a}\t{b}\n" for a, b in sorted(fails)), encoding="utf-8")
        raise ContractError(
            f"[fsd50k] {len(fails)} clip(s) failed to download; the full list is in {report}. Re-run "
            "'autosqa datagen noise fetch' to fetch only the missing clips: "
            + "; ".join(f"{a}: {b}" for a, b in sorted(fails)[:10])
        )
    stale = root / "fetch_failures.tsv"
    if stale.exists():
        stale.unlink()  # every clip is now present


def fetch_urbansound8k(root: str | Path, *, repo: str, revision: str | None = None, retries: int) -> None:
    hub = _hf_hub()
    from autosqa.datagen.distortion.base import require_backend

    pq = require_backend("pyarrow.parquet", needed_by="downloading UrbanSound8K", extra="hf")
    HfApi, hf_hub_download = hub.HfApi, hub.hf_hub_download

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "UrbanSound8K.csv"
    if not meta.exists():
        meta.write_bytes(Path(hf_hub_download(repo, "UrbanSound8K.csv", repo_type="dataset", revision=revision)).read_bytes())
    print(f"[urbansound8k] metadata -> {meta}")
    siblings = HfApi().dataset_info(repo, revision=revision).siblings
    shards = sorted(s.rfilename for s in siblings if s.rfilename.endswith(".parquet"))
    print(f"[urbansound8k] {len(shards)} parquet shards")
    n_ok = 0
    for i, shard in enumerate(shards, 1):
        path = hf_hub_download(repo, shard, repo_type="dataset", revision=revision)
        table = pq.read_table(path, columns=["audio", "slice_file_name"])
        audio, names = table.column("audio").to_pylist(), table.column("slice_file_name").to_pylist()
        for a, name in zip(audio, names, strict=True):
            out = root / "clips16k" / (Path(name).stem + ".flac")
            if not out.exists():
                transcode_to_flac(a["bytes"], out)
            n_ok += 1
        del table, audio
        try:  # free the shard immediately (tight quotas)
            os.remove(os.path.realpath(path))
        except OSError:
            pass
        print(f"[urbansound8k] shard {i}/{len(shards)} -> {n_ok} clips", flush=True)
    print(f"[urbansound8k] done: {n_ok} clips")


def fetch_esc50(root: str | Path, *, url: str, retries: int) -> None:
    """Download the ESC-50 GitHub tarball and extract it into ``root`` (its top directory stripped)."""
    root = Path(root)
    if (root / "meta" / "esc50.csv").exists():
        print(f"[esc50] exists -> {root}")
        return
    data = _get(url, retries, timeout=600)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        with tarfile.open(tmp_path, "r:gz") as tar:
            members = []
            for m in tar.getmembers():
                parts = Path(m.name).parts
                if len(parts) < 2 or ".." in parts or Path(m.name).is_absolute() or not (m.isfile() or m.isdir()):
                    continue
                m.name = str(Path(*parts[1:]))  # strip "ESC-50-master/"
                members.append(m)
            tar.extractall(root, members=members)
    finally:
        tmp_path.unlink(missing_ok=True)
    n = len(list((root / "audio").glob("*.wav"))) if (root / "audio").is_dir() else 0
    print(f"[esc50] extracted into {root}: {n} clips")
