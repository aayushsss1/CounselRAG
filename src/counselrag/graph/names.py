"""Find the cases that a citation or a name could mean.

A person or a model may write "763 us 537", half of a name, or a name with a letter missing. The
answer is a short list, and each candidate says how it was found, because a case with one party
in common is not the case that was asked for.
"""

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from difflib import SequenceMatcher, get_close_matches

from ..ingest.match import _words, same_name
from .build import keys
from .cases import _AGENCIES, _AGENCY
from .citations import find
from .store import Case

_YEAR = re.compile(r"\b(1[789]\d\d|20\d\d)\b")
# "763 us 537" in the middle of a text. The usual ways to write a citation are found by ``find``.
_LOOSE = re.compile(r"\b\d{1,3}\s+[A-Za-z][A-Za-z.\s]{0,12}?\s*,?\s+\d{1,4}\b")
_VERSUS = re.compile(r"\s+v(?:s|ersus)?\.?\s+", re.IGNORECASE)
_ALIKE = 0.8  # share of letters in common, as in ``same_name``
_ENOUGH = 0.25  # share of the words asked for, by weight, that a name must have
_CLOSEST = 200  # names to compare party by party
# Ways of being found by a citation, unless the text also gives the name of another case.
CITED = ("citation", "citation and name", "citation and one party")


class Names:
    def __init__(self, cases: Iterable[Case]):
        self._cases = list(cases)
        self._at = defaultdict(list)
        self._having = defaultdict(list)  # word: the cases with it in their name
        for case in self._cases:
            for citation in case.citations:
                volume, reporter, page = citation.split()
                self._at[reporter, int(volume), int(page)].append(case)
            for word in _all_words(case.name):
                self._having[word].append(case)
        count = max(1, len(self._cases))
        # A rare word says more about which case is meant than "United" does.
        self._weight = {w: math.log(1 + count / len(found)) for w, found in self._having.items()}
        self._unknown = math.log(1 + count)

    def search(self, text: str) -> tuple[list[tuple[Case, str]], bool]:
        """The best candidates first, each with how it was found, and whether the text has a
        citation that belongs to none of the cases."""
        text = _AGENCY.sub(lambda m: _AGENCIES[m[0]], text)
        cited, name = _split(text)
        year = _YEAR.search(name)
        here = {case.case_id: case for key in cited for case in self._at.get(key, ())}.values()
        here = sorted(here, key=lambda case: (not case.listed, -case.times_cited, case.case_id))
        if not _all_words(name):
            return [(case, "citation") for case in here], bool(cited) and not here
        how = {"both": "citation and name", "one": "citation and one party"}
        for same, label in how.items():
            if agree := [case for case in here if same_name(name, case.name) == same]:
                return [(case, label) for case in agree], False
        found = [(case, "citation, but another name") for case in here]
        known = {case.case_id for case in here}
        named = self._named(name, int(year[1]) if year else None)
        return found + [x for x in named if x[0].case_id not in known], bool(cited) and not here

    def _named(self, name: str, year: int | None) -> list[tuple[Case, str]]:
        asked = _all_words(name)
        total, shared, by_id = 0.0, defaultdict(float), {}
        for word in sorted(asked):  # the order of a set changes from run to run
            alike = self._alike(word)
            weight = max((self._weight[w] for w in alike), default=self._unknown)
            total += weight
            best = defaultdict(float)
            for other, likeness in alike.items():
                for case in self._having[other]:
                    by_id[case.case_id] = case
                    best[case.case_id] = max(best[case.case_id], likeness)
            for case_id, likeness in best.items():
                shared[case_id] += likeness * weight

        def closeness(case_id: str) -> float:
            """Falls with every word that only one of the two names has."""
            own = math.fsum(self._weight[w] for w in _all_words(by_id[case_id].name))
            return shared[case_id] / (total + own)

        enough = [i for i in shared if shared[i] >= _ENOUGH * total]
        ranked = []
        for case_id in sorted(enough, key=lambda i: (-closeness(i), i))[:_CLOSEST]:
            case = by_id[case_id]
            both = same_name(name, case.name) == "both"
            # "Alpha v. Beta" also agrees with "Beta v. Alpha", which is often another case.
            swapped = not _first_party(name) & _first_party(case.name)
            if not both:
                how = "part of the name"
            elif not asked <= _all_words(case.name):
                how = "similar name"
            else:
                how = "name, parties swapped" if swapped else "name"
            years = min(3, abs(case.decided.year - year)) if year else 0
            part = round(5 * shared[case_id] / total)
            rank = (not both, years, -part, swapped, -case.times_cited, -closeness(case_id))
            ranked.append((rank, case, how))
        ranked.sort(key=lambda x: x[0])
        return [(case, how) for _, case, how in ranked]

    def _alike(self, word: str) -> dict[str, float]:
        """The word itself, or if no name has it, those that differ by a letter or two."""
        if word in self._weight:
            return {word: 1.0}
        near = [w for w in self._weight if abs(len(w) - len(word)) <= 2]
        close = get_close_matches(word, near, 5, _ALIKE)
        return {w: SequenceMatcher(None, word, w).ratio() for w in close}


def _all_words(name: str) -> frozenset[str]:
    rare, common = _words(name)
    return rare | common


def _first_party(name: str) -> frozenset[str]:
    return _all_words(_VERSUS.split(name, maxsplit=1)[0])


def _split(text: str) -> tuple[set[tuple[str, int, int]], str]:
    """The citations in a text, and what is left of it."""
    cited, spans = set(), []
    for mention in find(text) if text.strip() else ():  # the library refuses an empty text
        if mention.form == "full" and mention.page:
            cited.add((mention.reporter, mention.volume, mention.page))
        spans.append((mention.start, mention.end))
    for start, end in reversed(spans):
        text = text[:start] + " " + text[end:]
    for loose in _LOOSE.findall(text):
        if found := keys([loose.replace(",", "")]):
            cited.update(found)
            text = text.replace(loose, " ")
    return cited, text
