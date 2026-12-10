"""Injection: mix labelled noise into clean speech and apply signal distortions, with exact ground truth.

``inject`` (:mod:`.inject`, a :class:`~autosqa.core.step.Step`) reads the speech
manifests and the frozen noise plan, decides per clip -- from a per-clip seeded
random stream -- whether it stays clean, receives noise, a distortion or both,
writes the degraded audio and records every injected event (type, time span,
label, SNR or synthesis parameters, and the exact source slice of the noise).

Two plug-in slots, both "one small class + one YAML line" (:mod:`.base`):

``DISTORTIONS``
    *What* is done to a span of the clip. Built-ins (:mod:`.distortions`):
    Pitch, Reverberation, Muffled, Clipping, Packet Loss, Vocoder artifacts,
    Monotone prosody, Mechanical/electric.
``PLACEMENTS``
    *Where* a noise clip goes and which part of it is used. Built-in
    (:mod:`.placements`): ``trim_to_content``.

:mod:`.mixing` holds the level definitions (gated RMS, SNR scaling, content
trimming) with a numpy and a torch backend; :mod:`.engine` the per-clip logic
and the documentation of the random stream; :mod:`.verify` the gates behind
``autosqa datagen inject verify``; :mod:`.trim_stats` the measurement tool for
choosing trimming parameters. See ``docs/injection.md``.
"""

from autosqa.datagen.distortion.base import (
    REQUIRED,
    Distortion,
    DistortionContext,
    MissingBackendError,
    Placement,
    Span,
    match_length,
    require_backend,
    time_bounds,
    validate_distortion_name,
)

__all__ = [
    "REQUIRED",
    "Distortion",
    "DistortionContext",
    "MissingBackendError",
    "Placement",
    "Span",
    "enabled_distortion_names",
    "match_length",
    "require_backend",
    "time_bounds",
    "validate_distortion_name",
]


def enabled_distortion_names(config) -> list[str]:
    """The labels of the distortions a run declares (``distortion.subtypes``), in YAML order.

    The closed vocabulary of distortion events: what a dimension declared with
    ``label_space: {from: distortions}`` is built from (``extract`` refuses an
    event outside it). ``config`` is a :class:`~autosqa.core.config.RunConfig`;
    built-ins must be registered (``import autosqa.builtins``). A run without
    a ``distortion.subtypes`` list declares no distortion: ``[]``. Every entry
    is validated exactly as ``inject`` validates it.
    """
    from autosqa.core.config import MISSING, ConfigError, get_path
    from autosqa.datagen.distortion.base import build_distortions

    subtypes = get_path(config.raw, "distortion.subtypes")
    if subtypes is MISSING or subtypes is None:
        return []
    if not isinstance(subtypes, list):
        raise ConfigError(f"expected a list of distortion entries, got {type(subtypes).__name__}", path="distortion.subtypes", source=config.source)
    return [d.name for d in build_distortions(subtypes, "distortion.subtypes")]
