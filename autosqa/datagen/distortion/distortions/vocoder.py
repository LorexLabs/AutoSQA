"""``Vocoder artifacts``: mel spectrogram -> Griffin-Lim re-synthesis (needs librosa)."""

from __future__ import annotations

import numpy as np

from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion, derived_seed, match_length, require_backend

__all__ = ["VocoderArtifacts"]

_NEEDED_BY = "the 'Vocoder artifacts' distortion"


@DISTORTIONS.register("Vocoder artifacts")
class VocoderArtifacts(Distortion):
    """Copy-synthesis through a mel spectrogram and Griffin-Lim phase reconstruction.

    The reconstructed phase gives the synthetic timbre of a neural or parametric
    vocoder while the speaker's prosody is kept. The output is cut or zero-padded
    to the input length and scaled to the input's peak. The random phase
    initialisation is seeded per clip (:func:`~autosqa.datagen.distortion.base.derived_seed`).
    """

    name = "Vocoder artifacts"
    span = (0.5, 1.0)
    defaults = {"n_fft": 1024, "hop": 256, "n_mels": 80, "n_iter": 32}

    def setup(self) -> None:
        require_backend("librosa", needed_by=_NEEDED_BY)

    def apply(self, seg, ctx):
        librosa = require_backend("librosa", needed_by=_NEEDED_BY)
        n_fft, hop = int(self.params["n_fft"]), int(self.params["hop"])
        n_mels, n_iter = int(self.params["n_mels"]), int(self.params["n_iter"])
        x = seg.astype("float32")
        mel = librosa.feature.melspectrogram(y=x, sr=ctx.sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=2.0)
        # librosa.feature.inverse.mel_to_audio, spelled out (its defaults kept) so that Griffin-Lim can be given a
        # seed: it starts from a random phase, and without one librosa draws it from fresh OS entropy
        stft = librosa.feature.inverse.mel_to_stft(mel, sr=ctx.sr, n_fft=n_fft, power=2.0)
        out = librosa.griffinlim(
            stft,
            n_iter=n_iter,
            hop_length=hop,
            win_length=None,
            n_fft=n_fft,
            window="hann",
            center=True,
            dtype=np.float32,
            length=None,
            pad_mode="constant",
            random_state=derived_seed(ctx, self.name),
        )
        out = match_length(out.astype("float32"), len(x))
        peak = np.max(np.abs(out)) + 1e-9
        out = out / peak * (np.max(np.abs(x)) + 1e-9)
        return out.astype("float32"), {"mode": "griffin_lim", "n_iter": n_iter, "n_mels": n_mels}
