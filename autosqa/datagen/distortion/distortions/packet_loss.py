"""``Packet Loss``: bursty frame loss (Gilbert-Elliott two-state model) with loss concealment. Pure numpy."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion

__all__ = ["PacketLoss"]

CONCEALMENTS = ("repeat", "noise", "zero")


@DISTORTIONS.register("Packet Loss")
class PacketLoss(Distortion):
    """Lose frames in bursts and conceal them.

    One frame length is drawn from ``frame_ms_choices``; a two-state chain then
    walks over the frames: a good frame turns bad with probability
    ``p_enter_bad``, a bad frame turns good again with probability ``p_exit_bad``
    (one ``random()`` draw per frame). A lost frame is replaced by the previous frame
    (``repeat``; the first frame is zeroed), by faint noise (``noise``) or by
    silence (``zero``). The loss rate is not a parameter: it emerges from the
    two transition probabilities and is reported in the event
    (``packet_loss_rate``).
    """

    name = "Packet Loss"
    span = (0.2, 0.5)
    defaults = {
        "frame_ms_choices": (10, 20, 40, 60),
        "gilbert_elliott": {"p_enter_bad": 0.05, "p_exit_bad": 0.5},
        "concealment": "repeat",
    }

    def __init__(self, **params):
        super().__init__(**params)
        choices = self.params["frame_ms_choices"]
        if not isinstance(choices, (list, tuple)) or not choices or not all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0 for c in choices
        ):
            raise ConfigError(f"Packet Loss: frame_ms_choices must be a non-empty list of positive numbers, got {choices!r}")
        self.params["frame_ms_choices"] = list(choices)
        ge = self.params["gilbert_elliott"]
        if not isinstance(ge, Mapping) or set(ge) != {"p_enter_bad", "p_exit_bad"}:
            raise ConfigError(f"Packet Loss: gilbert_elliott must be {{p_enter_bad, p_exit_bad}}, got {ge!r}")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0 for v in ge.values()):
            raise ConfigError(f"Packet Loss: gilbert_elliott probabilities must lie in [0, 1], got {dict(ge)!r}")
        self.params["gilbert_elliott"] = dict(ge)
        if self.params["concealment"] not in CONCEALMENTS:
            raise ConfigError(f"Packet Loss: concealment must be one of {CONCEALMENTS}, got {self.params['concealment']!r}")

    def apply(self, seg, ctx):
        rng = ctx.rng
        frame_ms = rng.choice(self.params["frame_ms_choices"])
        p_enter = self.params["gilbert_elliott"]["p_enter_bad"]
        p_exit = self.params["gilbert_elliott"]["p_exit_bad"]
        conceal = self.params["concealment"]
        chunk = max(1, int((frame_ms / 1000.0) * ctx.sr))
        n = seg.shape[-1] // chunk
        out = np.copy(seg)
        bad, lost = False, 0
        for i in range(n):
            bad = (rng.random() > p_exit) if bad else (rng.random() < p_enter)
            if not bad:
                continue
            lost += 1
            s, e = i * chunk, (i + 1) * chunk
            if conceal == "repeat" and i > 0:
                out[s:e] = seg[(i - 1) * chunk : i * chunk][: e - s]
            elif conceal == "noise":
                out[s:e] = (np.random.randn(e - s) * 1e-3).astype(out.dtype)
            else:
                out[s:e] = 0.0
        rate = lost / max(1, n)
        return out, {
            "packet_loss_rate": round(rate, 3),
            "frame_ms": frame_ms,
            "model": "gilbert_elliott",
            "concealment": conceal,
        }
