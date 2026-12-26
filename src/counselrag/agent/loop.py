"""One question, one condition, one model: ask, let it use its tools, and take its answer.

The loop is the same for every model and every condition with tools. The answer is always a
separate last step in a fixed format, so that no model gains by being better at formatting.
"""

import json
from dataclasses import asdict, dataclass, field

from .models import Model, Reply
from .toolbox import CALLS, CONDITIONS, Read, Toolbox

PROMPT = "answer-2"  # stored with every run; raise it when any words below change
CLOSED, SINGLE = "closed", "single"  # nothing to read, and one search made for the model
ALL = (CLOSED, SINGLE, *CONDITIONS)

_ROLE = "You answer questions about decisions of the United States Supreme Court."
_HOW = {
    CLOSED: "You cannot look anything up here. Answer from what you know about the decisions in "
    "the collection.",
    SINGLE: "Below the question are passages from the collection that a search found. You cannot "
    "search again. A decision may have been overruled by a later one, so look for passages of "
    "later decisions that say so.",
}
_WITH_TOOLS = f"""\
Look things up with the tools before you answer. You may make {CALLS} calls, and an answer that \
is not in what you read counts as a guess. A decision may have been overruled by a later one, so \
always check for that. A later decision that only cites, limits or criticizes a decision does not \
overrule it. Before you say that nothing overruled a decision, search the text of the opinions for \
its name together with "overruled". When you have found enough, stop calling tools and say what \
you found."""
_FINAL = "Now give your final answer in the requested format."

_CITED = {
    "type": "array", "items": {"type": "string"}, "maxItems": 5,
    "description": "Citations of the decisions that support the answer, such as 347 U.S. 483",
}  # fmt: skip
_EXPLANATION = {"type": "string", "description": "One to three sentences"}
_MAYBE = {"type": ["string", "null"]}
STATUSES = ("overruled", "overruled_in_part", "no_overruling_found", "cannot_determine")
# The explanation comes first, so that the model writes its reasons before it decides.
OVERRULING = {
    "type": "object",
    "properties": {
        "explanation": _EXPLANATION,
        "status": {"type": "string", "enum": list(STATUSES)},
        "overruled_by": _MAYBE | {"description": "Name of the overruling decision, or null"},
        "overruled_by_citation": _MAYBE | {"description": "Its citation, or null"},
        "year": {"type": ["integer", "null"], "description": "Year of the overruling, or null"},
        "citations": _CITED,
    },
    "required": [
        "explanation", "status", "overruled_by", "overruled_by_citation", "year", "citations"
    ],
}  # fmt: skip


def outcome(answers: list[str]) -> dict:
    """The format for questions about what the Court did with a judgment."""
    properties = {
        "explanation": _EXPLANATION,
        "outcome": {"type": "string", "enum": [*answers, "cannot_determine"]},
        "citations": _CITED,
    }
    return {"type": "object", "properties": properties, "required": list(properties)}


@dataclass
class Run:
    answer: dict | None  # nothing if the model did not manage to give one
    steps: list[dict] = field(default_factory=list)  # each call with what came back
    calls: int = 0
    characters: int = 0  # what it was given to read
    case_ids: list[str] = field(default_factory=list)
    replies: list[dict] = field(default_factory=list)  # tokens and seconds of every step


def answer(
    question: str,
    rules: str,
    condition: str,
    model: Model,
    toolbox: Toolbox | None = None,
    schema: dict = OVERRULING,
) -> Run:
    """``rules`` are the instructions that are published with the questions, for all models."""
    if (toolbox is None) != (condition == CLOSED):
        raise ValueError(f"wrong tools for the condition {condition!r}")
    read, run = Read(), Run(None)
    asked = question
    if condition == SINGLE:
        found = toolbox.passages(question, read)
        run.steps.append({"tool": SINGLE, "arguments": {}, "found": found})
        asked += f"\n\nPassages:\n{found}"
    how = _HOW.get(condition, _WITH_TOOLS)
    messages = [
        {"role": "system", "content": f"{_ROLE}\n\n{rules.strip()}\n\n{how}"},
        {"role": "user", "content": asked},
    ]
    while condition in CONDITIONS and not read.done:
        reply = model.reply(messages, toolbox.specs)
        _count(run, reply)
        messages.append(reply.message)
        if not reply.calls:
            break
        for call in reply.calls:
            found = toolbox.call(call.name, call.arguments, read)
            messages.append({"role": "tool", "tool_name": call.name, "content": found})
            run.steps.append({"tool": call.name, "arguments": call.arguments, "found": found})
    messages.append({"role": "user", "content": _FINAL})
    last = model.reply(messages, schema=schema)
    _count(run, last)
    run.answer = _parsed(last.text, schema)
    run.calls, run.characters, run.case_ids = read.calls, read.characters, sorted(read.case_ids)
    return run


def _count(run: Run, reply: Reply) -> None:
    kept = asdict(reply)
    run.replies.append(
        {k: kept[k] for k in ("text", "thinking", "read", "written", "seconds", "cut_off")}
    )


def _parsed(text: str, schema: dict) -> dict | None:
    """The answer, if it has the right form. A wrong form is not repaired, only counted."""
    try:
        found = json.loads(text)
    except ValueError:
        return None
    if not isinstance(found, dict) or not found.keys() >= set(schema["required"]):
        return None
    chosen = [k for k, v in schema["properties"].items() if "enum" in v]
    return found if all(found[k] in schema["properties"][k]["enum"] for k in chosen) else None
