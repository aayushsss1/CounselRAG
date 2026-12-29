"""Ask a language model for its next step. Every model is used through ``Model``, so all of them
go through the same loop."""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

_URL = "http://localhost:11434/api/"
_TRIES, _PAUSE = 3, 20  # seconds, because a server that was restarted needs a while
# What Ollama 0.40 says when a model wrote a call that it cannot read: the first two for Qwen, the
# others for Granite. That is a mistake of the model, and it would make the same one again.
_UNREADABLE = (
    "expected element type",
    "XML syntax error",
    "returned invalid tool call arguments",
    "output that does not match the expected",
)


class NoReply(Exception):
    """The model gave no reply to this question, also not when it was asked again."""


@dataclass(frozen=True)
class Call:
    name: str  # empty if the call could not be read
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

    def __init__(self, name: str, think: bool = False, window: int = 32768, most: int = 2000):
        # The usual settings of some models are random, and punish repeating words such as names.
        self._options = {
            "temperature": 0, "seed": 1, "num_ctx": window, "num_predict": most,
            "presence_penalty": 0, "repeat_penalty": 1,
        }  # fmt: skip
        self._name, self._think = name, think
        # The same name can stand for another file after an update.
        digests = {x["name"]: x["digest"] for x in self._get("tags")["models"]}
        if name not in digests:
            raise ValueError(f"Ollama has no model {name!r}, only {', '.join(sorted(digests))}.")
        digest = digests[name][:12]
        self.settings = {"model": name, "digest": digest, "think": think, **self._options}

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
        used = answer.get("prompt_eval_count", 0) + answer.get("eval_count", 0)
        if used >= self._options["num_ctx"]:  # the beginning would be cut off without a word
            raise NoReply(f"{used} tokens do not fit into the window")
        return Reply(
            message.get("content", ""),
            [_call(x["function"]) for x in message.get("tool_calls") or []]
            + [Call("", {})] * answer.get("unreadable", False),
            message.get("thinking", ""),
            answer.get("prompt_eval_count", 0),
            answer.get("eval_count", 0),
            round(time.monotonic() - start, 2),
            answer.get("done_reason") == "length",
            message,
        )

    def _post(self, body: dict) -> dict:
        # In pieces, because one call that Ollama cannot read makes it throw away a whole reply.
        data = json.dumps(body | {"stream": True, "keep_alive": "10m"}).encode()
        request = urllib.request.Request(_URL + "chat", data, {"Content-Type": "application/json"})
        for left in reversed(range(_TRIES)):
            try:
                return _joined(_pieces(request))
            except (OSError, http.client.HTTPException) as problem:
                if getattr(problem, "code", 500) < 500:
                    raise  # the request is wrong, which is a mistake of this program
                if not left:
                    raise NoReply(str(problem)) from problem
                time.sleep(_PAUSE)
        raise AssertionError

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(_URL + path, timeout=60) as response:
            return json.load(response)


def _pieces(request: urllib.request.Request) -> Iterator[dict]:
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            for line in response:
                yield json.loads(line)
    except urllib.error.HTTPError as problem:
        if problem.code < 500:
            raise
        try:  # before the first piece an error has a code, and after it only these words
            yield {"error": json.loads(problem.read())["error"]}
        except (ValueError, KeyError, TypeError):
            yield {"error": str(problem)}


def _joined(pieces: Iterable[dict]) -> dict:
    """One reply from its pieces. After a call that cannot be read nothing more comes, also not
    how many tokens there were."""
    text, thinking, calls, end = "", "", [], None
    for piece in pieces:
        if "error" in piece:
            problem = piece["error"] or "the server failed without a reason"
            # Only "EOF" is an empty call of Qwen. A lost connection has more words around it.
            if problem != "EOF" and not any(x in problem for x in _UNREADABLE):
                raise ConnectionError(problem)
            end = {"unreadable": True}
            break
        message = piece["message"]
        text += message.get("content") or ""
        thinking += message.get("thinking") or ""
        calls += message.get("tool_calls") or []
        if piece.get("done"):
            end = piece
    if end is None:
        raise ConnectionError("the reply did not come to its end")
    whole = {"role": "assistant", "content": text}
    whole |= {"thinking": thinking} if thinking else {}
    whole |= {"tool_calls": calls} if calls else {}
    return end | {"message": whole}


def _call(function: dict) -> Call:
    arguments = function.get("arguments")
    return Call(function.get("name", ""), arguments if isinstance(arguments, dict) else {})
