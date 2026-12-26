"""Score the answers to benchmark questions. The rules are fixed, and no model judges anything.

An answer about overruling is right if it says rightly whether the case was overruled, and if so by
which decision and in what year. Whether all of the case was overruled or only a part is scored
apart from that, because the official table is not reliable there. If several decisions overruled
the case, any one of them will do, because the question asks for one.

The decision is right if its citation is. Without a citation that we know, both parties and the
year must fit. An answer that lists several decisions, or that says "not overruled" and still names
a decision that did it, is wrong.
"""

import random
import re
from collections import defaultdict
from collections.abc import Iterable
from math import comb
from statistics import mean

from ..graph.names import Names
from ..retrieve.words import citations

RIGHT, WRONG, DECLINED, NONE = "right", "wrong", "declined", "no usable answer"
UNKNOWN = "cannot_determine"
OVERRULED = ("overruled", "overruled_in_part")
_SAME = ("name", "name, parties swapped", "citation and name")
_WRITTEN = re.compile(r"(\d+)(us|sct|led2d|led)(\d+)")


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
        names_one = bool(answer.get("overruled_by") or answer.get("overruled_by_citation"))
        parts = {"scope": given == status}
        if status in OVERRULED:
            parts["overruled_or_not"] = given in OVERRULED
            if not question.get("overruler_unsure"):
                by = list(zip(wanted["by"], wanted["years"], strict=True))
                same = [year for cite, year in by if self._same(answer, cite, year)]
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
        return {case.case_id for case, how in self._names.search(text)[0] if "citation" in how}

    def _same(self, answer: dict, cite: str, year: int) -> bool:
        name = answer.get("overruled_by") or ""
        given = citations(answer.get("overruled_by_citation") or "") or citations(name)
        wanted = {case.case_id: case for case, _ in self._names.search(cite)[0]}
        right = citations(cite) | {
            x.replace(" ", "").lower() for case in wanted.values() for x in case.citations
        }
        others = [self._cited(_WRITTEN.sub(r"\1 \2 \3", x)) for x in given - right]
        if any(ids - wanted.keys() for ids in others):
            return False
        if given & right:
            return True
        name = re.sub(r"\bU\. ?S\.(?= v\.|$)", "United States", name)
        named = (
            {x.case_id for x, how in self._names.search(name)[0] if how in _SAME} if name else ()
        )
        return answer.get("year") == year and bool(wanted.keys() & set(named))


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
