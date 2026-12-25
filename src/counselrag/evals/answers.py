"""Compare what the two readers wrote, and decide which labels need a closer look."""

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

SAYS_OVERRULED = {"overruled", "overruled_in_part", "rejected_without_saying_so"}
ANSWERS = SAYS_OVERRULED | {"not_overruled", "cannot_tell"}


@dataclass(frozen=True)
class Answer:
    item: str
    answer: str
    passage: str = ""
    quote: str = ""
    by: str = ""


def read(folder: Path) -> dict[str, Answer]:
    found = {}
    for path in sorted(folder.glob("packet_*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                answer = Answer(**{k: str(record.get(k) or "") for k in Answer.__annotations__})
                if answer.item in found:
                    raise ValueError(f"item {answer.item} was answered twice")
                found[answer.item] = answer
    return found


def _plain(text: str) -> str:
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip(" .\"'").lower()


def problem(answer: Answer | None, item: Mapping) -> str:
    """Why an answer cannot be used as it stands, or nothing."""
    if answer is None:
        return "missing"
    if answer.answer not in ANSWERS:
        return "unknown answer"
    if answer.answer == "cannot_tell":
        return ""
    if not answer.quote:
        return "no quote"
    if not any(_plain(answer.quote) in _plain(x["text"]) for x in item["excerpts"]):
        return "quote not in the passages"
    return ""


def verdict(kind: str, a: Answer, b: Answer) -> str:
    """Whether two readings settle a label. The readers never knew what was expected."""
    yes = [x.answer in SAYS_OVERRULED for x in (a, b)]
    if kind == "overruled":
        return "confirmed" if all(yes) else "look again"
    return "look again" if any(yes) else "confirmed"


def agreement(pairs: list[tuple[Answer, Answer]]) -> dict:
    """How often the readers agree on "overruled or not", with Cohen's kappa."""

    def group(answer: Answer) -> str:
        return "yes" if answer.answer in SAYS_OVERRULED else answer.answer

    n = len(pairs)
    if not n:
        return {"items": 0}
    same = sum(group(a) == group(b) for a, b in pairs) / n
    first, second = (Counter(group(pair[i]) for pair in pairs) for i in (0, 1))
    chance = sum(first[k] * second[k] for k in first) / n**2
    kappa = (same - chance) / (1 - chance) if chance < 1 else 1.0
    return {"items": n, "agree": round(same, 3), "kappa": round(kappa, 3)}


def settle(kind: str, a: Answer, b: Answer, c: Answer | None, clear: bool = True) -> str:
    """What becomes of an item: "settled", "owner", "excluded" or "third reading".

    Controls are easy to replace, so any lasting doubt removes one. An overruled case needs
    two readers who see the overruling. Otherwise the owner decides. ``clear`` is false if a
    quotation was wrong or the passages use another name for the case.
    """
    if clear and verdict(kind, a, b) == "confirmed":
        return "settled"
    if c is None:
        return "third reading"
    yes = [x.answer in SAYS_OVERRULED for x in (a, b)]
    if kind == "control":
        return "settled" if c.answer == "not_overruled" and not all(yes) else "excluded"
    return "settled" if c.answer in SAYS_OVERRULED and any(yes) else "owner"
