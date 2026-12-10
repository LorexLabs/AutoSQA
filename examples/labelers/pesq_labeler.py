"""Example labeler: PESQ (``pip install pesq``) of the degraded clip against its clean reference.

This is the fifteen-line example of docs/labelers.md as a runnable file. Reference it by path:

    labelers:
      pesq: {use: ./examples/labelers/pesq_labeler.py:Pesq, mode: wb, workers: 16}

and read it from a dimension with ``source: pesq.pesq``.
"""

from autosqa.core.audio import load_pair
from autosqa.datagen.labeling import PerClipLabeler


class Pesq(PerClipLabeler):
    name = "pesq"  # default instance id
    requires = frozenset({"audio:degraded", "audio:clean"})  # what every clip must have
    provides = {"pesq": "scalar"}  # output field -> dimension kind
    config_keys = frozenset({"mode"})  # parameters you accept from YAML

    def worker_setup(self):  # once per worker process: import the optional package here, not at the top
        from pesq import pesq  # any library you like; `autosqa datagen label list` then works without it

        self._pesq = pesq

    def label_one(self, clip):  # one clip; runs in a process pool
        clean, degraded, sr = load_pair(clip, sr=16000)
        return {"pesq": float(self._pesq(sr, clean, degraded, self.params["mode"]))}
