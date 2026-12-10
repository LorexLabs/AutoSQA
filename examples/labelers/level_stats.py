"""A labeler whose fields come from its configuration: simple level statistics of each clip.

The YAML chooses which statistics to compute, and the instance provides exactly those fields::

    labelers:
      level: {use: ./level_stats.py:LevelStats, stats: [rms_dbfs, peak_dbfs]}

The class does not set ``provides``; it overrides the classmethod ``provides_for(params)``, which receives the
``labelers.<id>`` section (without the base keys) and returns ``{field: kind}``. Every instance then carries its
own ``self.provides``, and ``label run`` checks the dimensions file against what each configured instance
provides (a dimension ``source: level.rms_dbfs`` is accepted only when ``rms_dbfs`` is in ``stats``).
"""

from __future__ import annotations

import numpy as np

from autosqa.core.audio import load_audio
from autosqa.core.config import ConfigError
from autosqa.datagen.labeling import PerClipLabeler

_EPS = 1e-10
#: statistic name -> function of the mono samples (float32 in [-1, 1])
STATS = {
    "rms_dbfs": lambda x: 20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + _EPS),
    "peak_dbfs": lambda x: 20.0 * np.log10(np.max(np.abs(x)) + _EPS),
    "clipped_fraction": lambda x: float(np.mean(np.abs(x) >= 0.999)),
}


class LevelStats(PerClipLabeler):
    name = "level_stats"
    requires = frozenset({"audio:degraded"})
    config_keys = frozenset({"stats"})

    @classmethod
    def provides_for(cls, params):
        stats = params.get("stats")
        if not isinstance(stats, list) or not stats or any(s not in STATS for s in stats):
            raise ConfigError(f"'stats' must be a non-empty list drawn from {sorted(STATS)}, got {stats!r}")
        return {s: "scalar" for s in stats}

    def label_one(self, clip):
        wav, _ = load_audio(clip.degraded, mono=True)
        if wav.size == 0:
            return self.failure("empty audio file")
        return {s: round(float(STATS[s](wav)), 4) for s in self.provides}
