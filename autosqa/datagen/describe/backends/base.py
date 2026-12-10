"""The LLM backend protocol: text requests in, raw text out.

A backend is the only place that knows how a model is reached (a local vLLM
engine, a ``transformers`` model, an HTTP endpoint). The description steps hand
it :class:`ChatRequest` objects and read back ``(id, raw text)`` pairs; prompts,
cleaning, validation and resume are the steps' business.

Writing one
-----------
Subclass :class:`LLMBackend`, list the parameters you accept with their defaults
and implement :meth:`~LLMBackend.generate`::

    from autosqa.datagen.describe.backends.base import LLMBackend

    class EchoBackend(LLMBackend):
        defaults = {"text": "The clip is clean."}

        def generate(self, requests):
            for request in requests:
                yield request.id, self.params["text"]

and name it in ``run.yaml`` by file path (or register it under a short name
with ``@LLM_BACKENDS.register("echo")``)::

    describe:
      backend: {use: ./echo_backend.py:EchoBackend, text: "A quiet recording."}

Rules of the protocol
---------------------
* ``__init__(**params)`` only validates: an unknown key is a
  :class:`~autosqa.core.errors.ConfigError` that lists the accepted keys, a
  parameter whose default is :data:`REQUIRED` must be given. Nothing is imported
  or loaded yet, so a typo surfaces before a GPU is allocated.
* ``setup()`` imports the model library and loads the model. A missing package
  is an error that names the pip extra to install (:func:`require_package`).
* ``generate(requests)`` yields one ``(id, text, finish_reason)`` per request,
  in any order. ``finish_reason`` is ``"stop"`` (the model ended its answer),
  ``"length"`` (cut at the token limit), another string the API reports, or
  ``None`` when the API gives none; ``describe.collect`` drops a ``"length"``
  answer as ``truncated`` (an answer cut mid-sentence is never a description),
  so a backend must report it. A request that failed for good (after the
  backend's own retries) is yielded as ``(id, self.failure(reason), None)``;
  the step counts those and applies its ``max_error_rate`` gate (default 0).
  Any exception aborts the run: only what the backend explicitly declares a
  per-request failure is ever skipped.
* ``close()`` releases the model.

``chunk`` is accepted by every backend: the number of requests handed to one
``generate()`` call. The step checkpoints after each call, so it is also how
much work a killed job can lose.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from autosqa.core.errors import AutoSQAError, ConfigError, RegistryError
from autosqa.core.registry import LLM_BACKENDS

__all__ = [
    "REQUIRED",
    "BackendError",
    "ChatRequest",
    "Failure",
    "LLMBackend",
    "build_backend",
    "require_package",
]

#: Default of a parameter that must be given.
REQUIRED: Any = object()
#: Requests per ``generate()`` call when neither the class nor the configuration says otherwise.
DEFAULT_CHUNK = 256


class BackendError(AutoSQAError):
    """The backend cannot work at all (missing package, missing credential, endpoint refuses every request)."""


@dataclass(frozen=True)
class ChatRequest:
    """One prompt: ``id`` (the clip id), an optional system text and the user turn."""

    id: str
    system: str | None
    user: str

    def messages(self) -> list[dict[str, str]]:
        """The request as chat messages (the system turn is left out when there is none)."""
        turns = [{"role": "system", "content": self.system}] if self.system else []
        return [*turns, {"role": "user", "content": self.user}]


@dataclass(frozen=True)
class Failure:
    """The outcome of a request that failed for good; ``reason`` ends up in the record's ``error`` field."""

    reason: str


def require_package(module: str, *, extra: str, purpose: str) -> Any:
    """Import ``module`` or raise a :class:`BackendError` that names the pip extra providing it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise BackendError(
            f"{purpose} needs the Python package '{module.split('.')[0]}', which is not installed ({exc}). "
            f"Install it with: pip install 'autosqa[{extra}]'"
        ) from exc


class LLMBackend:
    """Base class of every LLM backend; see the module docstring."""

    #: Accepted parameters and their defaults (:data:`REQUIRED` for a mandatory one). ``chunk`` is always accepted.
    defaults: ClassVar[Mapping[str, Any]] = {}

    def __init__(self, **params: Any):
        cls = type(self)
        accepted = {"chunk": DEFAULT_CHUNK, **dict(cls.defaults)}
        unknown = sorted(k for k in params if k not in accepted)
        if unknown:
            raise ConfigError(
                f"backend {cls.__module__}.{cls.__qualname__} does not accept {unknown}; accepted keys: {sorted(accepted)}"
            )
        missing = sorted(k for k, v in accepted.items() if v is REQUIRED and k not in params)
        if missing:
            raise ConfigError(f"backend {cls.__module__}.{cls.__qualname__} needs {missing}")
        self.params: dict[str, Any] = {**{k: v for k, v in accepted.items() if v is not REQUIRED}, **params}
        chunk = self.params["chunk"]
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
            raise ConfigError(f"chunk must be a positive integer, got {chunk!r}")
        self.chunk: int = chunk
        #: Set by the step before ``setup()`` (``--device``); backends that place a model themselves read it.
        self.device: str | None = None

    def setup(self) -> None:
        """Import the model library and load the model. Optional."""

    def generate(self, requests: Sequence[ChatRequest]) -> Iterator[tuple[str, str | Failure, str | None]]:
        """Yield ``(id, raw text, finish_reason)`` for every request, in any order; ``(id, self.failure(reason), None)`` for a failed one."""
        raise NotImplementedError(f"{type(self).__qualname__} must implement generate()")

    def close(self) -> None:
        """Release the model. Optional."""

    @staticmethod
    def failure(reason: str) -> Failure:
        """Mark one request as failed (counted, gated by the step's ``max_error_rate``)."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("a failure needs a non-empty reason")
        return Failure(reason.strip())


def build_backend(cfg: Any, *, where: str) -> LLMBackend:
    """Instantiate the backend described by ``cfg`` = ``{use: <spec>, ...parameters}``.

    ``use`` goes through the ``LLM_BACKENDS`` registry (a registered name,
    ``pkg.mod:Class`` or ``./file.py:Class``). ``where`` is the dotted path of
    ``cfg`` in ``run.yaml`` and prefixes every error.
    """
    if not isinstance(cfg, Mapping):
        raise ConfigError(f"expected a mapping {{use: <backend>, ...}}, got {type(cfg).__name__}", path=where)
    use = cfg.get("use")
    if not isinstance(use, str) or not use.strip():
        raise ConfigError(
            f"missing required key: a backend name or spec (registered: {', '.join(LLM_BACKENDS.names()) or 'none'})",
            path=f"{where}.use",
        )
    try:
        cls = LLM_BACKENDS.get(use)
    except RegistryError as exc:
        raise ConfigError(str(exc), path=f"{where}.use") from exc
    if not (isinstance(cls, type) and issubclass(cls, LLMBackend)):
        raise ConfigError(f"use: {use} resolves to {cls!r}, which is not an LLMBackend subclass", path=f"{where}.use")
    try:
        return cls(**{k: v for k, v in cfg.items() if k != "use"})
    except ConfigError as exc:
        raise ConfigError(str(exc), path=where) from None
    except TypeError as exc:  # a subclass with its own __init__ signature
        raise ConfigError(f"backend '{use}' rejected its parameters: {exc}", path=where) from exc


def run_requests(backend: LLMBackend, requests: Sequence[ChatRequest], *, step: str) -> dict[str, tuple[str | Failure, str | None]]:
    """Call ``backend.generate`` and check its contract: exactly one ``(text, finish_reason)`` per request id."""
    from autosqa.core.errors import ContractError

    expected = {req.id for req in requests}
    results: dict[str, tuple[str | Failure, str | None]] = {}
    for item in backend.generate(requests):
        if not (isinstance(item, tuple) and len(item) == 3):
            raise ContractError(
                f"step '{step}': the backend must yield (id, text, finish_reason) triples "
                f"(finish_reason: 'stop', 'length', another API value, or None), got {item!r}"
            )
        rid, text, finish = item
        if rid not in expected:
            raise ContractError(f"step '{step}': the backend returned a result for unknown id '{rid}'")
        if rid in results:
            raise ContractError(f"step '{step}': the backend returned two results for id '{rid}'")
        if not isinstance(text, (str, Failure)):
            raise ContractError(
                f"step '{step}': the backend returned {type(text).__name__} for '{rid}'; expected text or self.failure(reason)"
            )
        if finish is not None and not isinstance(finish, str):
            raise ContractError(f"step '{step}': finish_reason for '{rid}' must be a string or None, got {finish!r}")
        results[rid] = (text, None if isinstance(text, Failure) else finish)
    missing = [req.id for req in requests if req.id not in results]
    if missing:
        raise ContractError(
            f"step '{step}': the backend returned no result for {len(missing)} request(s): {', '.join(missing[:20])}"
        )
    return results
