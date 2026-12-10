"""A user-defined distortion: squeeze a span of the clip into the telephone band.

Enable it with one line under ``distortion.subtypes`` of your preset (the path is relative to the preset, or
absolute)::

    - {use: ./examples/distortions/telephone_band.py:TelephoneBand, low_hz: 300, high_hz: 3400}
"""

import numpy as np

from autosqa.datagen.distortion import Distortion


class TelephoneBand(Distortion):
    name = "Telephone band"  # the label written into the events, the training targets and the metrics
    span = (0.4, 0.9)  # default span, as a share of the clip (override per run with span_ratio: [a, b])
    defaults = {"low_hz": 300.0, "high_hz": 3400.0}  # the accepted YAML parameters and their defaults

    def apply(self, seg, ctx):
        # seg: float32 mono samples of the span. ctx.rng is the clip's own random stream: the same clip always
        # gets the same draw, whatever the number of workers or the order of processing.
        high = self.params["high_hz"] * ctx.rng.uniform(0.9, 1.0)
        spectrum = np.fft.rfft(seg)
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / ctx.sr)
        spectrum[(freqs < self.params["low_hz"]) | (freqs > high)] = 0.0
        out = np.fft.irfft(spectrum, n=len(seg)).astype(np.float32)
        return out, {"low_hz": self.params["low_hz"], "high_hz": round(high, 1)}  # -> the event's "params"
