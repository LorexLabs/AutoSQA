"""``openai_compat``: any endpoint that speaks the OpenAI chat-completions protocol.

Parameters::

    use: openai_compat
    base_url: https://api.deepseek.com      # required; "/chat/completions" is appended
    model: deepseek-chat                    # required
    api_key_env: DEEPSEEK_API_KEY           # required: the NAME of the environment variable holding the key
    max_tokens: 8192
    temperature: null                       # null: the provider's default
    concurrency: 8                          # requests in flight
    max_retries: 5                          # retries per request after the first attempt
    timeout: 600                            # seconds per HTTP request
    retry_base_delay: 1.0                   # seconds; doubles per retry when the server names no delay
    max_retry_delay: 60.0
    extra_body: {}                          # merged into the JSON body (provider-specific switches)
    chunk: 64                               # requests per generate() call; progress is checkpointed after each

The key is read from the environment and from nowhere else: there is no key
file and no key in ``run.yaml`` (which is copied into every run directory).

Retries and failures. HTTP 408/409/425/429 and 5xx, timeouts and connection
errors are retried up to ``max_retries`` times; the wait is the server's
``Retry-After`` header when it sends one (seconds or an HTTP date), otherwise
``retry_base_delay * 2**attempt``, both capped at ``max_retry_delay``. A request
that still fails, and a request the server rejects with 400/413/422 (too long,
filtered), is a *per-request failure*: it is yielded as ``failure(reason)``,
counted by the step and gated by its ``max_error_rate`` (default 0). HTTP
401/403/404 mean that no request can succeed (wrong key, wrong URL, unknown
model) and abort the run at once.

The implementation uses only the standard library (``urllib``): one POST per
request needs no SDK, and the retry policy above stays in one visible place.
"""

from __future__ import annotations

import email.utils
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.registry import LLM_BACKENDS
from autosqa.datagen.describe.backends.base import REQUIRED, BackendError, ChatRequest, Failure, LLMBackend

__all__ = ["OpenAICompatBackend", "parse_retry_after"]

RETRYABLE_STATUS = frozenset({408, 409, 425, 429})
FATAL_STATUS = frozenset({401, 403, 404})


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Seconds to wait according to a ``Retry-After`` header (delta seconds or an HTTP date); ``None`` when unusable."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


@LLM_BACKENDS.register("openai_compat")
class OpenAICompatBackend(LLMBackend):
    defaults = {
        "base_url": REQUIRED,
        "model": REQUIRED,
        "api_key_env": REQUIRED,
        "max_tokens": 8192,
        "temperature": None,
        "concurrency": 8,
        "max_retries": 5,
        "timeout": 600,
        "retry_base_delay": 1.0,
        "max_retry_delay": 60.0,
        "extra_body": {},
        "chunk": 64,
    }

    def __init__(self, **params: Any):
        super().__init__(**params)
        p = self.params
        for key in ("base_url", "model", "api_key_env"):
            if not isinstance(p[key], str) or not p[key].strip():
                raise ConfigError(f"{key} must be a non-empty string, got {p[key]!r}")
        if not p["base_url"].startswith(("http://", "https://")):
            raise ConfigError(f"base_url must start with http:// or https://, got {p['base_url']!r}")
        for key in ("concurrency", "max_tokens"):
            if isinstance(p[key], bool) or not isinstance(p[key], int) or p[key] < 1:
                raise ConfigError(f"{key} must be a positive integer, got {p[key]!r}")
        if isinstance(p["max_retries"], bool) or not isinstance(p["max_retries"], int) or p["max_retries"] < 0:
            raise ConfigError(f"max_retries must be a non-negative integer, got {p['max_retries']!r}")
        if not isinstance(p["extra_body"], Mapping):
            raise ConfigError(f"extra_body must be a mapping, got {type(p['extra_body']).__name__}")
        self._key: str | None = None
        self._sleep = time.sleep  # replaced by tests
        #: Retries performed since setup(), for the step summary.
        self.n_retries = 0
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return self.params["base_url"].rstrip("/") + "/chat/completions"

    def setup(self) -> None:
        name = self.params["api_key_env"]
        key = os.environ.get(name, "").strip()
        if not key:
            raise BackendError(
                f"environment variable {name} is not set (api_key_env: {name}); export the API key there -- "
                "keys are never read from a file or from run.yaml"
            )
        self._key = key

    # -- one request -----------------------------------------------------------------

    def _body(self, request: ChatRequest) -> bytes:
        p = self.params
        body: dict[str, Any] = {"model": p["model"], "messages": request.messages(), "max_tokens": p["max_tokens"]}
        if p["temperature"] is not None:
            body["temperature"] = p["temperature"]
        body.update(dict(p["extra_body"]))
        return json.dumps(body).encode("utf-8")

    def _post(self, body: bytes) -> str:
        req = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        with urllib.request.urlopen(req, timeout=self.params["timeout"]) as resp:  # noqa: S310 - scheme checked in __init__
            return resp.read().decode("utf-8")

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        p = self.params
        wait = retry_after if retry_after is not None else float(p["retry_base_delay"]) * (2**attempt)
        return min(float(wait), float(p["max_retry_delay"]))

    def _one(self, request: ChatRequest) -> tuple[str | Failure, str | None]:
        body = self._body(request)
        attempts = self.params["max_retries"] + 1
        last = "no attempt was made"
        for attempt in range(attempts):
            retry_after: float | None = None
            try:
                text = self._post(body)
                return _content_of(text)  # (content, finish_reason)
            except urllib.error.HTTPError as exc:
                detail = _error_detail(exc)
                if exc.code in FATAL_STATUS:
                    raise BackendError(
                        f"{self.url} answered HTTP {exc.code} ({detail}); no request can succeed: check base_url, "
                        f"model and the key in ${self.params['api_key_env']}"
                    ) from exc
                last = f"HTTP {exc.code}: {detail}"
                if exc.code not in RETRYABLE_STATUS and exc.code < 500:
                    return self.failure(f"{last} (not retried)"), None
                retry_after = parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
            except _MalformedResponse as exc:
                last = f"malformed response: {exc}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = f"connection error: {getattr(exc, 'reason', None) or exc}"
            if attempt + 1 < attempts:
                with self._lock:
                    self.n_retries += 1
                self._sleep(self._delay(attempt, retry_after))
        return self.failure(f"{last} (after {attempts} attempt(s))"), None

    # -- the protocol -----------------------------------------------------------------

    def generate(self, requests: Sequence[ChatRequest]) -> Iterator[tuple[str, str | Failure, str | None]]:
        if self._key is None:
            raise BackendError("the openai_compat backend was not set up (call setup() before generate())")
        with ThreadPoolExecutor(max_workers=self.params["concurrency"]) as pool:
            futures = {pool.submit(self._one, req): req.id for req in requests}
            try:
                for future in as_completed(futures):
                    text, finish = future.result()
                    yield futures[future], text, finish
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    def close(self) -> None:
        self._key = None


class _MalformedResponse(Exception):
    pass


def _content_of(text: str) -> tuple[str, str | None]:
    """``(choices[0].message.content, choices[0].finish_reason)`` of a chat-completions response body."""
    try:
        data = json.loads(text)
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise _MalformedResponse(f"{type(exc).__name__}: {exc}; body starts with {text[:200]!r}") from exc
    finish = choice.get("finish_reason") if isinstance(choice, dict) else None
    if finish is not None and not isinstance(finish, str):
        raise _MalformedResponse(f"finish_reason is {type(finish).__name__}, not text")
    if content is None:
        return "", finish
    if not isinstance(content, str):
        raise _MalformedResponse(f"message.content is {type(content).__name__}, not text")
    return content, finish


def _error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - the body is only a diagnostic
        body = ""
    return " ".join(body.split())[:300] or str(exc.reason)
