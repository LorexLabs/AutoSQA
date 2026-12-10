"""The built-in distortions, one module each; importing this package registers all of them in ``DISTORTIONS``."""

from autosqa.datagen.distortion.distortions import (  # noqa: F401
    clipping,
    mechanical,
    monotone,
    muffled,
    packet_loss,
    pitch,
    reverberation,
    vocoder,
)
