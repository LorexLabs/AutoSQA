"""``transformers``: plain ``AutoModelForCausalLM`` batch generation, for a machine without vLLM.

Parameters::

    use: transformers
    model: Qwen/Qwen3.5-9B          # required: hub id or local directory
    max_new_tokens: 1024
    temperature: 0.0                # 0 = greedy decoding
    batch_size: 8                   # prompts per forward pass (left-padded)
    torch_dtype: bfloat16
    stop: []                        # the text is cut at the first stop string
    chunk: 256                      # prompts per generate() call; progress is checkpointed after each
    chat_template_kwargs: {enable_thinking: false}
    model_args: {}                  # passed through to from_pretrained(...)
    generate_args: {}               # passed through to model.generate(...)

The device is the step's ``--device`` (default ``cuda`` when available, else an
error: a 9B model on CPU is not a default anyone wants by accident; pass
``--device cpu`` to ask for it).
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

__all__ = ["TransformersBackend"]


@LLM_BACKENDS.register("transformers")
class TransformersBackend(LLMBackend):
    defaults = {
        "model": REQUIRED,
        "max_new_tokens": 1024,
        "temperature": 0.0,
        "batch_size": 8,
        "torch_dtype": "bfloat16",
        "stop": [],
        "chunk": 256,
        "chat_template_kwargs": {"enable_thinking": False},
        "model_args": {},
        "generate_args": {},
    }

    def __init__(self, **params: Any):
        super().__init__(**params)
        for key in ("chat_template_kwargs", "model_args", "generate_args"):
            if not isinstance(self.params[key], Mapping):
                raise ConfigError(f"{key} must be a mapping, got {type(self.params[key]).__name__}")
        size = self.params["batch_size"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ConfigError(f"batch_size must be a positive integer, got {size!r}")
        stop = self.params["stop"]
        if isinstance(stop, str) or not isinstance(stop, Sequence) or not all(isinstance(s, str) and s for s in stop):
            raise ConfigError(f"stop must be a list of non-empty strings, got {stop!r}")
        self._torch: Any = None
        self._model: Any = None
        self._tokenizer: Any = None

    def setup(self) -> None:
        torch = require_package("torch", extra="datagen", purpose="the 'transformers' LLM backend")
        transformers = require_package("transformers", extra="hf", purpose="the 'transformers' LLM backend")
        device = self.device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            raise BackendError("the 'transformers' LLM backend found no CUDA device; pass --device cpu to run on the CPU anyway")
        dtype = getattr(torch, str(self.params["torch_dtype"]), None)
        if dtype is None:
            raise ConfigError(f"torch_dtype {self.params['torch_dtype']!r} is not a torch dtype")
        tokenizer = transformers.AutoTokenizer.from_pretrained(self.params["model"], padding_side="left")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.params["model"], torch_dtype=dtype, **dict(self.params["model_args"])
        )
        self._torch, self._tokenizer, self._model = torch, tokenizer, model.to(device).eval()
        self.device = device

    def _prompt(self, request: ChatRequest) -> str:
        return self._tokenizer.apply_chat_template(
            request.messages(), tokenize=False, add_generation_prompt=True, **dict(self.params["chat_template_kwargs"])
        )

    def generate(self, requests: Sequence[ChatRequest]) -> Iterator[tuple[str, str | Failure, str | None]]:
        if self._model is None:
            raise BackendError("the transformers backend was not set up (call setup() before generate())")
        p = self.params
        sampling: dict[str, Any] = {"do_sample": False} if not p["temperature"] else {"do_sample": True, "temperature": p["temperature"]}
        for start in range(0, len(requests), p["batch_size"]):
            batch = requests[start : start + p["batch_size"]]
            enc = self._tokenizer([self._prompt(r) for r in batch], return_tensors="pt", padding=True).to(self.device)
            with self._torch.no_grad():
                out = self._model.generate(
                    **enc,
                    max_new_tokens=p["max_new_tokens"],
                    pad_token_id=self._tokenizer.pad_token_id,
                    **sampling,
                    **dict(p["generate_args"]),
                )
            generated = out[:, enc["input_ids"].shape[1] :]
            texts = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
            for i, (req, text) in enumerate(zip(batch, texts, strict=True)):
                yield req.id, _cut_at_stop(text, p["stop"]), self._finish_reason(generated[i], p["max_new_tokens"])

    def _finish_reason(self, row: Any, max_new_tokens: int) -> str:
        """``"length"`` when the row ran to ``max_new_tokens`` without an end-of-sequence token, else ``"stop"``."""
        ids = list(row.tolist() if hasattr(row, "tolist") else row)
        eos = getattr(self._tokenizer, "eos_token_id", None)
        if eos is not None and eos in ids:
            return "stop"
        return "length" if len(ids) >= max_new_tokens else "stop"

    def close(self) -> None:
        self._model = None
        self._tokenizer = None


def _cut_at_stop(text: str, stops: Sequence[str]) -> str:
    cuts = [i for i in (text.find(s) for s in stops) if i >= 0]
    return text[: min(cuts)] if cuts else text
