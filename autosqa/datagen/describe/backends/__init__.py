"""LLM backends of the description stage: ``vllm``, ``transformers``, ``openai_compat`` (registry ``LLM_BACKENDS``).

Importing this package registers the three built-ins; none of them imports its
model library before ``setup()``. See :mod:`autosqa.datagen.describe.backends.base`
for the protocol and for how to write your own.
"""

from __future__ import annotations

from autosqa.datagen.describe.backends import openai_compat, transformers, vllm  # noqa: F401  (registration)
from autosqa.datagen.describe.backends.base import (
    REQUIRED,
    BackendError,
    ChatRequest,
    Failure,
    LLMBackend,
    build_backend,
    require_package,
    run_requests,
)

__all__ = [
    "REQUIRED",
    "BackendError",
    "ChatRequest",
    "Failure",
    "LLMBackend",
    "build_backend",
    "require_package",
    "run_requests",
]
