"""Keyword search (BM25) over all passages, with citations and party names as words."""

import bm25s
import numpy as np

from .store import Passages
from .words import WORDS_VERSION, citations, words


def build(passages: Passages) -> None:
    """Index every passage together with the name, year and citations of its own decision, the
    way another opinion would cite it. Citations in books that nobody cites are left out."""
    about = {}
    for case_id, case in passages.cases.items():
        known = [citation for citation in case.citations if citations(citation)]
        about[case_id] = words(" ; ".join([case.name, str(case.decided.year), *known]))
    numbers: dict[str, int] = {}
    contents = []
    for start in range(0, len(passages), 10_000):
        rows = range(start, min(start + 10_000, len(passages)))
        for row, text in zip(rows, passages.texts(rows), strict=True):
            both = about[passages.case_ids[row]] + words(text)
            contents.append([numbers.setdefault(word, len(numbers)) for word in both])
    index = bm25s.BM25(k1=1.2, b=0.75)  # the usual settings
    index.index((contents, numbers), show_progress=False)
    folder = passages.folder / "keywords"
    index.save(folder, show_progress=False)
    passages.sign(folder, words=WORDS_VERSION)


class Keywords:
    def __init__(self, index: bm25s.BM25):
        self._index = index

    @classmethod
    def load(cls, passages: Passages) -> "Keywords":
        """The index stays on disk. Only the parts that a search needs are read."""
        folder = passages.folder / "keywords"
        passages.check(folder, words=WORDS_VERSION)
        return cls(bm25s.BM25.load(folder, mmap=True, show_progress=False))

    def search(self, query: str, allowed: np.ndarray, n: int) -> np.ndarray:
        """The best rows first. Passages that share no word with the question are left out."""
        wanted = words(query)
        if not wanted:
            return np.array([], int)
        scores = np.where(allowed, self._index.get_scores(wanted), 0)
        return best(scores, scores > 0, n)


def best(scores: np.ndarray, allowed: np.ndarray, n: int) -> np.ndarray:
    """The rows with the highest scores, among those allowed. Ties go to the earlier row."""
    rows = np.flatnonzero(allowed)
    if len(rows) > n:
        lowest = np.partition(scores[rows], -n)[-n]
        rows = rows[scores[rows] >= lowest]
    return rows[np.argsort(-scores[rows], kind="stable")][:n]
