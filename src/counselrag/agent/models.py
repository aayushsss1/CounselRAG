"""Ask a language model for its next step. Every model is used through ``Model``, so all of them
go through the same loop."""

import json
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

_URL = "http://localhost:11434/api/chat"


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict


@dataclass(frozen=True)
class Reply:
    text: str
    calls: list[Call] = field(default_factory=list)
    thinking: str = ""
    read: int = 0  # tokens
    written: int = 0  # tokens, with those of the thinking
    seconds: float = 0.0
    cut_off: bool = False  # it reached the most tokens that it may write
    message: dict = field(default_factory=dict)  # what to send back as the model's own turn


class Model(Protocol):
    settings: dict  # all that could change an answer; stored with every run

    def reply(
        self, messages: Sequence[dict], tools: Sequence[dict] = (), schema: dict | None = None
    ) -> Reply:
        """The next step. With a ``schema``, a text in that JSON format and no tool calls."""


class Local:
    """A model that runs on this computer through Ollama."""

    def __init__(self, name: str, think: bool = False, window: int = 16384, most: int = 2000):
        # The usual settings of some models are random, and punish repeating words such as names.
        self._options = {
            "temperature": 0, "seed": 1, "num_ctx": window, "num_predict": most,
            "presence_penalty": 0, "repeat_penalty": 1,
        }  # fmt: skip
        self._name, self._think = name, think
        self.settings = {"model": name, "think": think, **self._options}

    def reply(
        self, messages: Sequence[dict], tools: Sequence[dict] = (), schema: dict | None = None
    ) -> Reply:
        body = {"model": self._name, "messages": list(messages), "options": self._options}
        # Thinking comes before the JSON, and a small model can think until no room is left for it.
        body["think"] = self._think and schema is None
        if tools:
            body["tools"] = [{"type": "function", "function": x} for x in tools]
        if schema:
            body["format"] = schema
        start = time.monotonic()
        answer = self._post(body)
        message = answer["message"]
        return Reply(
            message.get("content", ""),
            [_call(x["function"]) for x in message.get("tool_calls") or []],
            message.get("thinking", ""),
            answer.get("prompt_eval_count", 0),
            answer.get("eval_count", 0),
            round(time.monotonic() - start, 2),
            answer.get("done_reason") == "length",
            message,
        )

    def _post(self, body: dict) -> dict:
        data = json.dumps(body | {"stream": False, "keep_alive": "10m"}).encode()
        request = urllib.request.Request(_URL, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)


def _call(function: dict) -> Call:
    arguments = function.get("arguments")
    return Call(function.get("name", ""), arguments if isinstance(arguments, dict) else {})
