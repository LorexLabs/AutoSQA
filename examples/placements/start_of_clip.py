"""A user-defined placement: the noise always starts together with the speech and lasts at most ``max_seconds``.

Enable it under ``noise.placement`` of your preset::

    placement: {use: ./examples/placements/start_of_clip.py:StartOfClip, max_seconds: 2.0}
"""

from autosqa.datagen.distortion import Span


class StartOfClip:
    def __init__(self, max_seconds: float = 3.0):  # keyword arguments = the accepted YAML parameters
        self.max_seconds = float(max_seconds)

    def place(self, speech_dur, noise, sr, rng):
        # noise: the whole noise clip, mono float32 at the run's sample rate; rng: the clip's own random stream.
        n = min(len(noise), int(min(self.max_seconds, speech_dur) * sr))
        offset = rng.randint(0, len(noise) - n)  # which part of a longer noise clip is used
        return Span(start_sec=0.0, end_sec=n / sr, src_offset=offset, src_len=n)
