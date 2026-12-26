"""Find the passages that answer a question best: ``search_passages``.

Keyword search is strong on names and citations, vector search on meaning. Their two lists are
merged, and then a model reads the question together with each of the best passages. Each part
can be left out, so that its worth can be measured.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .keywords import Keywords
from .models import Embedder, Reranker
from .store import Passages
from .vectors import Vectors
from .words import citations

RESULTS = 4  # passages in one answer, so that one search cannot use up the reading budget
_DEPTH = 1000  # rows asked of each search, more than the longest decision has
_CANDIDATES = 50  # rows that are left for the reranker to read


@dataclass(frozen=True)
class Rules:
    """How the lists become one answer. ``check_search`` changes these to show their worth."""

    per_decision: int = 2  # passages of one decision in an answer, unless there is nothing else
    citations_first: bool = True  # passages with the citation that was asked for come first
    headings: bool = False  # the reranker also reads the name, citation and year of the decision
    first_order: bool = True  # the order before reranking counts as much as the reranker's


USUAL = Rules()


@dataclass(frozen=True)
class Found:
    passage_id: str
    case_id: str
    case_name: str
    citation: str
    decided: date
    opinion_type: str
    text: str


def merge(rankings: Iterable[Sequence[int]]) -> list[int]:
    """Reciprocal rank fusion. It uses only the order, because the scores of two searches
    cannot be compared. 60 is the usual constant."""
    scores = defaultdict(float)
    for ranking in rankings:
        for place, row in enumerate(ranking, start=1):
            scores[row] += 1 / (60 + place)
    return sorted(scores, key=lambda row: (-scores[row], row))


class Search:
    def __init__(
        self,
        passages: Passages,
        keywords: Keywords | None = None,
        vectors: Vectors | None = None,
        reranker: Reranker | None = None,
        rules: Rules = USUAL,
    ):
        self._passages, self._keywords, self._vectors = passages, keywords, vectors
        self._reranker, self._rules = reranker, rules

    @classmethod
    def open(cls, data: Path, embedder: str, reranker: str) -> "Search":
        """The full search, from the indexes that ``counselrag.retrieve.build`` made."""
        passages = Passages(data)
        vectors = Vectors.load(passages, embedder, Embedder(embedder))
        return cls(passages, Keywords.load(passages), vectors, Reranker(reranker))

    def search_passages(
        self,
        query: str,
        case_ids: Collection[str] | None = None,
        before: date | str | int | None = None,
        most: int = RESULTS,
    ) -> list[Found]:
        """At most four passages, the best first, unless ``most`` says otherwise.

        ``case_ids`` keeps to these decisions. ``before`` keeps to decisions made before that
        day, so nothing later can slip in.
        """
        rows = self.rank(query, self._passages.allowed(case_ids, before))[:most]
        found = []
        for row, text in zip(rows, self._passages.texts(rows), strict=True):
            case_id = self._passages.case_ids[row]
            case = self._passages.cases[case_id]
            kind = self._passages.types[self._passages.opinion_ids[row]]
            found.append(
                Found(
                    self._passages.ids[row], case_id, case.name, case.citation, case.decided,
                    kind, text,
                )
            )  # fmt: skip
        return found

    def rank(self, query: str, allowed: np.ndarray) -> list[int]:
        """The rows of up to 50 passages, the best first."""
        most = max(RESULTS, self._rules.per_decision)
        by_word, by_meaning = (
            self._spread(search.search(query, allowed, _DEPTH), most)[:_CANDIDATES]
            if search
            else []
            for search in (self._keywords, self._vectors)
        )
        rows = merge([by_word, by_meaning])[:_CANDIDATES]
        texts = dict(zip(rows, self._passages.texts(rows), strict=True))
        if self._reranker and rows:
            scores = self._reranker.scores(query, self._read_by_reranker(rows, texts))
            reranked = [rows[n] for n in np.argsort(-scores, kind="stable")]
            # The reranker gives names little weight, so the order before it counts once more.
            # Both lists must hold every passage. One that is missing from a list could never win.
            rows = merge([reranked, rows]) if self._rules.first_order else reranked
        if self._rules.citations_first and (cited := citations(query)):
            rows.sort(key=lambda row: -len(cited & self._citations(row, texts[row])))
        return self._spread(rows, self._rules.per_decision)

    def _read_by_reranker(self, rows: list[int], texts: dict[int, str]) -> list[str]:
        if not self._rules.headings:
            return [texts[row] for row in rows]
        headings = self._passages.headings(rows)
        return [f"{line}\n{texts[row]}" for line, row in zip(headings, rows, strict=True)]

    def _citations(self, row: int, text: str) -> set[str]:
        """What a passage cites, and the citations of its own decision. A model that compares
        meaning does not see that these numbers matter more than a similar name."""
        own = self._passages.cases[self._passages.case_ids[row]].citations
        return citations(" ; ".join([*own, text]))

    def _spread(self, rows: Iterable[int], most: int) -> list[int]:
        """Put the best few passages of each decision before the rest of them.

        All passages of a decision carry its name. A question that names it would otherwise get
        only those, and never what later decisions say about it.
        """
        seen = Counter()
        first, rest = [], []
        for row in rows:
            case_id = self._passages.case_ids[row]
            seen[case_id] += 1
            (first if seen[case_id] <= most else rest).append(int(row))
        return first + rest
