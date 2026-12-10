"""A complete LLM backend in a dozen lines: it answers every prompt with a canned text.

Use it to try the description steps without a model or a GPU:

    describe:
      backend: {use: ./examples/llm_backends/echo_backend.py:EchoBackend, text: "The recording is clean."}

``replies`` maps a clip id to its own answer; a clip listed in ``fail`` is reported as a failed request; a clip
listed in ``truncate`` is answered with ``finish_reason`` ``"length"`` (what a real model reports when it hits the
token limit; ``describe collect`` drops such an answer as ``truncated``).
"""

from autosqa.datagen.describe.backends.base import LLMBackend


class EchoBackend(LLMBackend):
    # The default text has more than describe.collect.min_words (25) words, so a first try keeps every description.
    defaults = {
        "text": "The recording is clean and the voice is natural: a steady speaker at a comfortable level, with no background sound, no interruption and no processing artefact anywhere in the clip, so nothing distracts from the words.",
        "replies": {},
        "fail": [],
        "truncate": [],
    }

    def generate(self, requests):  # yields (id, text, finish_reason); failure(reason) for a failed request
        for request in requests:
            if request.id in self.params["fail"]:
                yield request.id, self.failure("the echo backend was told to fail this clip"), None
            else:
                finish = "length" if request.id in self.params["truncate"] else "stop"
                yield request.id, self.params["replies"].get(request.id, self.params["text"]), finish
