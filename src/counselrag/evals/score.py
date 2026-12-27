"""Score the answers to benchmark questions. The rules are fixed, and no model judges anything.

An answer about overruling is right if it says rightly whether the case was overruled, and if so by
which decision and in what year. Whether all of the case was overruled or only a part is scored
apart from that, because the official table is not reliable there. If several decisions overruled
the case, any one of them will do, because the question asks for one.

The decision is right if its citation is, or if both parties and the year are. A wrong citation
beside a right name is counted by the citation check. An answer that lists several decisions, or
that says "not overruled" and still names a decision that did it, is wrong.
"""

import random
import re
from collections import defaultdict
from collections.abc import Iterable
from math import comb
from statistics import mean

from ..graph.names import CITED, Names
from ..retrieve.words import citations

RIGHT, WRONG, DECLINED, NONE = "right", "wrong", "declined", "no usable answer"
UNKNOWN = "cannot_determine"
OVERRULED = ("overruled", "overruled_in_part")
_SAME = ("name", "name, parties swapped", "similar name", "citation and name")  # both parties
_SERIES = {"us": "U.S.", "sct": "S. Ct.", "led": "L. Ed.", "led2d": "L. Ed. 2d"}
_WRITTEN = re.compile(rf"(\d+)({'|'.join(sorted(_SERIES, reverse=True))})(\d+)")
_NOTHING = re.compile(r"(?:none|null|n/a|not applicable)\b.*|unknown", re.IGNORECASE)
_VERSUS = re.compile(r"\sv(?:s|ersus)?\.?\s", re.IGNORECASE)
_OVERRULING = re.compile(r"[,(]?\s*(?:which )?overrul(?:ing|ed)\b", re.IGNORECASE)
_NEXT = re.compile(r"\s*;\s*|(?:,\s+|\s+and\s+)(?=[^;,]*\sv(?:s|ersus)?\.?\s)", re.IGNORECASE)


class Scorer:
    def __init__(self, names: Names):
        self._names = names

    def score(self, question: dict, answer: dict | None) -> dict:
        """The result, and for overruling questions which parts of the answer were right."""
        wanted = question["answer"]
        if answer is None:
            return {"result": NONE}
        if "outcome" in wanted:
            given = answer.get("outcome")
            right = given == wanted["outcome"]
            return {"result": RIGHT if right else DECLINED if given == UNKNOWN else WRONG}
        given, status = answer.get("status"), wanted["status"]
        names_one = bool(_given(answer, "overruled_by") or _given(answer, "overruled_by_citation"))
        parts = {"scope": given == status}
        if status in OVERRULED:
            parts["overruled_or_not"] = given in OVERRULED
            if not question.get("overruler_unsure"):
                by = list(zip(wanted["by"], wanted["years"], strict=True))
                same = [year for cite, year in by if self._same(answer, cite, year)]
                if self._lists_others(answer, [*wanted["by"], question.get("cite", "")]):
                    same = []
                parts["case"] = bool(same)
                parts["year"] = answer.get("year") in (same or wanted["years"])
        else:
            parts["overruled_or_not"] = given == status and not names_one
        if all(ok for part, ok in parts.items() if part != "scope"):
            return {"result": RIGHT, **parts}
        return {"result": DECLINED if given == UNKNOWN else WRONG, **parts}

    def check_citations(self, answer: dict | None, seen: Iterable[str], texts: Iterable[str]):
        """For each citation in an answer, whether the decision exists in the collection and
        whether the model was shown it: ``seen`` has the ids and ``texts`` all it could read."""
        if answer is None:
            return []
        given = [*answer.get("citations", ()), answer.get("overruled_by_citation")]
        shown, seen = citations(" ; ".join(texts)), set(seen)
        found = []
        for text in dict.fromkeys(x for x in given if x):
            ids = self._cited(text)
            read = bool(ids & seen) or bool(citations(text) & shown)
            found.append({"citation": text, "exists": bool(ids), "read": read})
        return found

    def _cited(self, text: str) -> set[str]:
        """The decisions that a citation in a text leads to."""
        return {case.case_id for case, how in self._names.search(text)[0] if how in CITED}

    def _named(self, name: str) -> set[str]:
        name = re.sub(r"\bU\. ?S\.(?= v\.|$)", "United States", name)
        return {x.case_id for x, how in self._names.search(name)[0] if how in _SAME}

    def _same(self, answer: dict, cite: str, year: int) -> bool:
        wanted, given = self._cited(cite), _citations(answer)
        if given & citations(cite) or any(self._cited(_write(x)) & wanted for x in given):
            return True
        name = _name(answer)
        return bool(name) and answer.get("year") == year and bool(self._named(name) & wanted)

    def _lists_others(self, answer: dict, allowed: list[str]) -> bool:
        """Whether an answer gives several decisions, and one of them neither overruled the case
        nor is the case itself. A single wrong citation is not a list."""
        fits = set().union(*(self._cited(x) for x in allowed if x))
        given = [found for x in _citations(answer) if (found := self._cited(_write(x)))]
        others = [found for found in given if not found & fits]
        if others and (len(others) < len(given) or not set.intersection(*others)):
            return True
        name = _name(answer)
        if len(_VERSUS.findall(name)) < 2:
            return False
        # Party names have commas and "and" in them too, so a piece counts only if it is a case.
        found = [self._named(x) for x in _NEXT.split(name) if _VERSUS.search(x)]
        return any(ids and not ids & fits for ids in found)


def _given(answer: dict, field: str) -> str:
    """A field of an answer. Some models write "None" where nothing should be."""
    text = (answer.get(field) or "").strip()
    return "" if _NOTHING.fullmatch(text) else text


def _name(answer: dict) -> str:
    """Only the first name in "X v. Y, overruling A v. B", because that one did it."""
    return _OVERRULING.split(_given(answer, "overruled_by"))[0]


def _citations(answer: dict) -> set[str]:
    return citations(_given(answer, "overruled_by_citation")) or citations(
        _given(answer, "overruled_by")
    )


def _write(word: str) -> str:
    """ "35led2d147" as a person would write it."""
    return _WRITTEN.sub(lambda m: f"{m[1]} {_SERIES[m[2]]} {m[3]}", word)


def rate(scores: Iterable[dict]) -> dict[str, float]:
    results = [x["result"] for x in scores]
    return {x: results.count(x) / len(results) for x in (RIGHT, WRONG, DECLINED, NONE)}


def difference(
    a: dict[str, bool], b: dict[str, bool], groups: dict[str, str], draws: int = 10_000
) -> tuple[float, float, float]:
    """How much more often ``a`` is right than ``b`` on the same questions, with a 95% interval.

    Whole groups are drawn again, because questions about one case or one overruling decision
    stand or fall together. Counting them one by one would make the interval too narrow.
    """
    if a.keys() != b.keys():
        raise ValueError("The two systems did not answer the same questions.")
    by_group = defaultdict(list)
    for i in a:
        by_group[groups[i]].append(a[i] - b[i])
    sums = [(sum(x), len(x)) for _, x in sorted(by_group.items())]
    rng, drawn = random.Random(1), []
    for _ in range(draws):
        again = rng.choices(sums, k=len(sums))
        drawn.append(sum(x for x, _ in again) / sum(n for _, n in again))
    drawn.sort()
    return mean(a[i] - b[i] for i in a), drawn[int(draws * 0.025)], drawn[int(draws * 0.975) - 1]


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> float:
    """The exact two-sided p-value, from the questions that only one of the two got right."""
    only_a = sum(a[i] and not b[i] for i in a)
    only_b = sum(b[i] and not a[i] for i in a)
    n = only_a + only_b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)
