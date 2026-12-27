"""The graph tools that every model gets: find a case, see who cites it, and what overruled it.

The answers are plain data, and ``as_json`` writes them for a model to read. What the graph does
not know is said in ``notes`` or in the field itself, never left for the model to guess. Dates
are written as 1954-05-17.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import date

from ..ingest.sources import CUTOFF
from ..ingest.text import CONCURRENCE, DISSENT, MAJORITY, MIXED, PLURALITY
from .names import Names
from .store import HIDDEN, Case, Graph, Link, Statement

CANDIDATES = 5
RESULTS = 20  # in one answer, however many cases were asked about
PASSAGES = 3  # for each overruling, because some are described in dozens of later opinions
TYPES = (MAJORITY, PLURALITY, CONCURRENCE, DISSENT, MIXED)
UNKNOWN_TYPE = "opinion type unknown"
_WRITTEN = {"US": "U.S.", "SCT": "S. Ct.", "LED": "L. Ed.", "LED2D": "L. Ed. 2d"}


@dataclass(frozen=True)
class Candidate:
    case_id: str
    name: str
    citation: str | None
    year: int
    found_by: str  # such as "citation and name" or "part of the name"


@dataclass(frozen=True)
class Found:
    asked: str
    candidates: list[Candidate]
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class InOpinion:
    type: str
    author: str | None
    times: int  # how often it cites the case
    how: str | None  # how sure the link is: "page and name" is best, "inside" the weakest


@dataclass(frozen=True)
class CitedOrCiting:
    case_id: str
    name: str
    citation: str | None
    decided: str
    opinions: list[InOpinion]  # those with the citation
    reported_with: list[str]  # ids of decisions that share the same text


@dataclass(frozen=True)
class Evidence:
    signal: str  # "own words" of the overruling decision, or a "later opinion"
    case_id: str  # the decision with the passage
    name: str
    decided: str
    opinion_type: str
    scope: str
    confidence: float
    text: str


@dataclass(frozen=True)
class Overruling:
    case_id: str | None  # the overruling decision, or empty if no passage names it
    name: str | None
    citation: str | None
    decided: str | None
    scope: str
    evidence: list[Evidence]
    evidence_total: int
    reported_later: bool  # every passage is from after the ``as_of`` date


@dataclass(frozen=True)
class Answer[T]:
    """What was found for one of the cases asked about."""

    case_id: str
    name: str | None
    total: int  # may be more than there are results
    results: list[T]
    notes: list[str] = field(default_factory=list)


class GraphTools:
    def __init__(self, graph: Graph):
        self._graph = graph
        self.has_overrulings = graph.has_overrulings
        self._cases = {case.case_id: case for case in graph.cases()}
        self.names = Names(self._cases.values())

    def find_case(self, names_or_citations: list[str] | str) -> list[Found]:
        """Up to five candidates for each name or citation, the most likely first."""
        return [self._find(text) for text in _several(names_or_citations)]

    def citing_cases(
        self,
        case_ids: list[str] | str,
        opinion_type: str | None = None,
        after: date | str | None = None,
        before: date | str | None = None,
    ) -> list[Answer[CitedOrCiting]]:
        """The decisions that cite each case, first those that cite it most, then the newest.

        ``after`` and ``before`` leave out the day itself. Two decisions that were reported
        together share one text. They count once, and ``reported_with`` names the other, because
        listing both would make one opinion look like two.
        """
        first, last = _day(after) or date.min, _day(before) or date.max

        def one(case: Case) -> tuple[list[CitedOrCiting], list[str]]:
            links = [
                x for x in self._graph.citing(case.case_id)
                if first < self._cases[x.case_id].decided < last
            ]  # fmt: skip
            kept, notes = _of_type(links, opinion_type)
            texts = defaultdict(set)
            for x in kept:
                texts[self._cases[x.case_id].source_row].add(x.case_id)
            return self._ranked(kept, [sorted(ids) for ids in texts.values()]), notes

        return self._answers(case_ids, one, _after_the_end(_day(before)))

    def cited_cases(
        self, case_ids: list[str] | str, opinion_type: str | None = None
    ) -> list[Answer[CitedOrCiting]]:
        """The decisions that each case cites, in the same order as ``citing_cases``."""

        def one(case: Case) -> tuple[list[CitedOrCiting], list[str]]:
            if case.source_row is None:
                return [], ["The collection does not have its text, so what it cites is unknown."]
            kept, notes = _of_type(self._graph.cited(case.case_id), opinion_type)
            return self._ranked(kept, [[i] for i in dict.fromkeys(x.case_id for x in kept)]), notes

        return self._answers(case_ids, one, [])

    def overruling_records(
        self, case_ids: list[str] | str, as_of: date | str | None = None
    ) -> list[Answer[Overruling]]:
        """The decisions known to have overruled each case, the best supported first.

        ``as_of`` is about when a decision was overruled, not about when an opinion said so. If
        an opinion of 1960 reports an overruling of 1940, the answer for 1950 has it, marked
        ``reported_later``. An overruling after ``as_of`` is left out without a trace.
        """
        if not self.has_overrulings:
            raise RuntimeError("This graph was built without overruling records.")
        last = _day(as_of) or date.max

        def one(case: Case) -> tuple[list[Overruling], list[str]]:
            said = self._graph.overrulings(case.case_id)
            left_out = any(x.overruling and self._day_of(x.overruling) > last for x in said)
            by = defaultdict(list)
            for x in said:
                if x.overruling:
                    shown = self._day_of(x.overruling) <= last
                else:  # a later passage that names no decision may mean the one left out
                    shown = not left_out or self._day_of(x.said_in) <= last
                if shown:
                    by[x.overruling].append(x)
            order = sorted(by, key=lambda i: (i is None, -max(x.confidence for x in by[i]), i))
            records = [self._overruling(i, by[i], last) for i in order]
            return records, _about_unnamed(records)

        return self._answers(case_ids, one, _after_the_end(_day(as_of)))

    def decided_in(self, year: int) -> list[str]:
        """The ids of all listed decisions of a year. For the lookup without a model only."""
        return [i for i, case in self._cases.items() if case.listed and case.decided.year == year]

    def _find(self, text: str) -> Found:
        candidates, not_known = self.names.search(text)
        notes = ["No decision in the collection is known by this citation."] if not_known else []
        same = sum(how == "name" for _, how in candidates)
        if not candidates:
            notes.append("No decision in the collection fits.")
        elif same > CANDIDATES:
            notes.append(f"{same} decisions have this name. A year or a citation tells them apart.")
        return Found(
            text,
            [
                Candidate(case.case_id, case.name, _citation(case), case.decided.year, how)
                for case, how in candidates[:CANDIDATES]
            ],
            notes,
        )

    def _answers(self, case_ids, one: Callable, notes: list[str]) -> list[Answer]:
        """Ask about each case, and divide the places in the answer fairly."""
        asked = list(dict.fromkeys(_several(case_ids)))
        found = [
            one(self._cases[i]) if i in self._cases else ([], ["No case has this id."])
            for i in asked
        ]
        places = _places([len(results) for results, _ in found])
        return [
            Answer(
                case_id,
                self._cases[case_id].name if case_id in self._cases else None,
                len(results),
                results[:n],
                own + notes,
            )
            for case_id, (results, own), n in zip(asked, found, places, strict=True)
        ]

    def _ranked(self, links: list[Link], groups: list[list[str]]) -> list[CitedOrCiting]:
        """One entry for each group of cases that share a text."""
        opinions = defaultdict(list)
        for x in links:
            opinions[x.case_id].append(
                InOpinion(_type(x.opinion_type), x.author or None, x.times, x.how)
            )
        entries = []
        for case_id, *others in groups:
            case, by = self._cases[case_id], opinions[case_id]
            rank = (-sum(x.times for x in by), -case.decided.toordinal(), case_id)
            day = case.decided.isoformat()
            entries.append(
                (rank, CitedOrCiting(case_id, case.name, _citation(case), day, by, others))
            )
        return [entry for _, entry in sorted(entries, key=lambda x: x[0])]

    def _day_of(self, case_id: str) -> date:
        return self._cases[case_id].decided

    def _overruling(self, case_id: str | None, said: list[Statement], last: date) -> Overruling:
        def order(x: Statement) -> tuple:
            hidden = x.evidence == HIDDEN  # last, because only a few passages are shown
            return hidden, x.said_in != case_id, self._day_of(x.said_in) > last, -x.confidence

        said = sorted(said, key=order)
        # The decision's own words say best how much it overruled.
        own = [x for x in said if x.said_in == case_id]
        scopes = {x.scope for x in own or said} - {"unclear"}
        case = self._cases[case_id] if case_id else None
        return Overruling(
            case_id,
            case and case.name,
            case and _citation(case),
            case and case.decided.isoformat(),
            scopes.pop() if len(scopes) == 1 else "unclear",
            [
                Evidence(
                    "own words" if x.said_in == case_id else "later opinion",
                    x.said_in,
                    self._cases[x.said_in].name,
                    self._cases[x.said_in].decided.isoformat(),
                    _type(x.opinion_type),
                    x.scope,
                    x.confidence,
                    x.evidence,
                )
                for x in said[:PASSAGES]
            ],
            len(said),
            all(self._day_of(x.said_in) > last for x in said),
        )


def as_json(answers: list[Found] | list[Answer]) -> str:
    """The answers of one call, as a model reads them."""
    return compact([asdict(x) for x in answers])


def compact(values: list[dict]) -> str:
    """In few characters, because a model may read only so many. Empty fields are left out, and
    the name of a case is written once and not again beside its id."""
    named = set()

    def short(value):
        if isinstance(value, list):
            return [short(x) for x in value]
        if not isinstance(value, dict):
            return value
        kept = {k: v for k, v in value.items() if v not in (None, "", []) and v is not False}
        if kept.get("case_id") in named:
            kept.pop("name", None)
        elif "name" in kept:
            named.add(kept.get("case_id"))
        return {k: short(v) for k, v in kept.items()}

    return json.dumps(short(values), ensure_ascii=False, separators=(",", ":"))


def _several(values: Iterable[str] | str) -> list[str]:
    """A model may send one text where a list is expected."""
    return [values] if isinstance(values, str) else list(values)


def _day(value: date | str | None) -> date | None:
    return date.fromisoformat(value) if isinstance(value, str) else value


def _after_the_end(day: date | None) -> list[str]:
    late = day and day > date.fromisoformat(CUTOFF)
    return [f"The collection ends on {CUTOFF}. Anything later is unknown."] if late else []


def _about_unnamed(records: list[Overruling]) -> list[str]:
    unnamed = [x for x in records if x.case_id is None]
    if not unnamed:
        return []
    note = "An opinion says it was overruled, but not by which decision, so the date is unknown."
    later = "That opinion is from after the date asked about, so it may not have happened by then."
    return [note, later] if unnamed[0].reported_later else [note]


def _type(opinion_type: str) -> str:
    """A text that may hold several opinions counts as unknown: nobody can say whose words it is."""
    return opinion_type if opinion_type in TYPES else UNKNOWN_TYPE


def _of_type(links: list[Link], wanted: str | None) -> tuple[list[Link], list[str]]:
    if wanted is None:
        return links, []
    if wanted not in TYPES:
        raise ValueError(f"opinion_type must be one of {', '.join(TYPES)}, not {wanted!r}")
    unknown = sum(x.opinion_type not in TYPES for x in links)
    note = f"Citing opinions left out because their type is unknown: {unknown}."
    return [x for x in links if x.opinion_type == wanted], [note] if unknown else []


def _places(lengths: list[int]) -> list[int]:
    """How many results each case may show. Places that one case does not need go to the others."""
    order = sorted((rank, n) for n, length in enumerate(lengths) for rank in range(length))
    kept = Counter(n for _, n in order[:RESULTS])
    return [kept[n] for n in range(len(lengths))]


def _citation(case: Case) -> str | None:
    """The best known citation as people write it. A few recent decisions have none."""
    order = list(_WRITTEN)
    best = min(case.citations, key=lambda x: order.index(x.split()[1]), default=None)
    if not best:
        return None
    volume, reporter, page = best.split()
    return f"{volume} {_WRITTEN[reporter]} {page}"
