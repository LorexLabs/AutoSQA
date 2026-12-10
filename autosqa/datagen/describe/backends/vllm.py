"""``vllm``: a local vLLM engine, one instance per GPU (shard the step for data parallelism).

Parameters (``describe.backend`` / ``describe.seed.backend``)::

    use: vllm
    model: Qwen/Qwen3.5-9B          # required: hub id or local directory
    max_new_tokens: 1024
    max_model_len: 4096
    gpu_memory_utilization: 0.9
    max_num_seqs: 256               # concurrent sequences
    temperature: 0.0                # greedy: the same prompt always gives the same text
    stop: []                        # stop strings
    chunk: 8000                     # prompts per engine call; progress is checkpointed after each
    chat_template_kwargs: {enable_thinking: false}
    engine_args: {}                 # passed through to vllm.LLM(...), overriding the defaults below
    sampling_args: {}               # passed through to vllm.SamplingParams(...)

Engine defaults: ``trust_remote_code=True``, ``enforce_eager=False`` and
``enable_prefix_caching=True`` -- every prompt shares the same system text and
few-shot block, so caching that prefix is an order of magnitude faster than
prefilling it per prompt. ``chat_template_kwargs`` switches the model's thinking
mode off; a vLLM too old to accept it is an error, not a silent fallback.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.registry import LLM_BACKENDS
from autosqa.datagen.describe.backends.base import (
    REQUIRED,
    BackendError,
    ChatRequest,
    Failure,
    LLMBackend,
    require_package,
)

__all__ = ["VllmBackend"]

ENGINE_DEFAULTS = {"trust_remote_code": True, "enforce_eager": False, "enable_prefix_caching": True}


@LLM_BACKENDS.register("vllm")
class VllmBackend(LLMBackend):
    defaults = {
        "model": REQUIRED,
        "max_new_tokens": 1024,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.9,
        "max_num_seqs": 256,
        "temperature": 0.0,
        "stop": [],
        "chunk": 8000,
        "chat_template_kwargs": {"enable_thinking": False},
        "engine_args": {},
        "sampling_args": {},
    }

    def __init__(self, **params: Any):
        super().__init__(**params)
        for key in ("chat_template_kwargs", "engine_args", "sampling_args"):
            if not isinstance(self.params[key], Mapping):
                raise ConfigError(f"{key} must be a mapping, got {type(self.params[key]).__name__}")
        stop = self.params["stop"]
        if isinstance(stop, str) or not isinstance(stop, Sequence) or not all(isinstance(s, str) and s for s in stop):
            raise ConfigError(f"stop must be a list of non-empty strings, got {stop!r}")
        self._llm: Any = None
        self._sampling: Any = None

    def engine_kwargs(self) -> dict[str, Any]:
        """The keyword arguments of ``vllm.LLM``: defaults, the named parameters, then ``engine_args``."""
        p = self.params
        return {
            **ENGINE_DEFAULTS,
            "model": p["model"],
            "max_model_len": p["max_model_len"],
            "gpu_memory_utilization": p["gpu_memory_utilization"],
            "max_num_seqs": p["max_num_seqs"],
            **dict(p["engine_args"]),
        }

    def sampling_kwargs(self) -> dict[str, Any]:
        p = self.params
        return {
            "temperature": p["temperature"],
            "max_tokens": p["max_new_tokens"],
            "stop": list(p["stop"]) or None,
            **dict(p["sampling_args"]),
        }

    def setup(self) -> None:
        vllm = require_package("vllm", extra="vllm", purpose="the 'vllm' LLM backend")
        self._llm = vllm.LLM(**self.engine_kwargs())
        self._sampling = vllm.SamplingParams(**self.sampling_kwargs())

    def generate(self, requests: Sequence[ChatRequest]) -> Iterator[tuple[str, str | Failure]]:
        if self._llm is None:
            raise BackendError("the vllm backend was not set up (call setup() before generate())")
        conversations = [req.messages() for req in requests]
        template_kwargs = dict(self.params["chat_template_kwargs"])
        extra = {"chat_template_kwargs": template_kwargs} if template_kwargs else {}
        try:
            outputs = self._llm.chat(conversations, self._sampling, **extra)
        except TypeError as exc:
            raise BackendError(
                f"this vLLM version does not accept chat_template_kwargs ({exc}); upgrade vLLM, or set "
                "chat_template_kwargs: {} only if the model has no thinking mode to switch off"
            ) from exc
        if len(outputs) != len(requests):
            raise BackendError(f"vLLM returned {len(outputs)} output(s) for {len(requests)} prompt(s)")
        for req, out in zip(requests, outputs, strict=True):
            finish = getattr(out.outputs[0], "finish_reason", None)
            yield req.id, out.outputs[0].text, None if finish is None else str(finish)

    def close(self) -> None:
        self._llm = None
        self._sampling = None
