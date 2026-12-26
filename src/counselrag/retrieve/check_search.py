"""Try each part of the search on neutral questions: ``python -m counselrag.retrieve.check_search``.

The questions are made from the opinions by a fixed rule. None is about whether a decision still
stands. The numbers are the share of questions with a right passage among the four returned:

- *itself*: given a decision's name, citation and year, a passage of that decision
- *citing*: for the same question, a passage in which another decision cites it
- *name only*: given just the name, a passage in which another decision cites it
- *exact words*: given 25 words in a row, the passage they come from
- *name and words*: given a decision's name and five words in a row, the passage they come from
- *same case*: given 40 words of one opinion, a passage of another opinion in that case

*decisions* is not a share. It is how many different decisions the four passages of *citing* show.

``--sample`` embeds and searches only some of the passages. That is easier than searching all,
so such numbers can compare models but do not say how good the search is. ``--keywords-only``
needs neither models nor their packages, so it can search all of them.

Each ``--rules`` tries the last search once more with other rules, for example
``--rules one --rules one heading``.
"""

import argparse
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import numpy as np

from .keywords import Keywords
from .models import EMBEDDERS, RERANKERS, Embedder, Reranker
from .search import RESULTS, Rules, Search
from .store import Passages
from .vectors import Vectors, with_headings
from .words import citations

CHANGES = {
    "one": {"per_decision": 1},  # passages of one decision in an answer
    "two": {"per_decision": 2},
    "no-limit": {"per_decision": 1000},
    "citations-anywhere": {"citations_first": False},
    "text": {"headings": False},  # what the reranker reads
    "heading": {"headings": True},
    "reranker-alone": {"first_order": False},
}


class Remembered(Passages):
    """Keeps the texts it has read, because every search asks for much the same ones."""

    def __init__(self, data: Path):
        super().__init__(data)
        self._read: dict[int, str] = {}

    def texts(self, rows: Sequence[int]) -> list[str]:
        new = [row for row in rows if row not in self._read]
        if new:
            self._read.update(zip(new, super().texts(new), strict=True))
        return [self._read[row] for row in rows]


class RememberedScores:
    """Asks the reranker only once about the same passages, whatever the other rules are."""

    def __init__(self, reranker: Reranker):
        self._scores = cache(reranker.scores)

    def scores(self, query: str, passages: Sequence[str]) -> np.ndarray:
        return self._scores(query, tuple(passages))


def questions(passages: Passages, each: int, rng: random.Random) -> dict[str, list[tuple]]:
    """For each kind: the text, and the row or the decision that is asked for."""
    by_citation = {c: i for i, case in passages.cases.items() for c in citations(case.citation)}
    opinions = defaultdict(set)
    for case_id, opinion_id in zip(passages.case_ids, passages.opinion_ids, strict=True):
        opinions[case_id].add(opinion_id)
    found = {"named": [], "name only": [], "exact words": [], "name and words": [], "same case": []}
    rows = rng.sample(range(len(passages)), min(len(passages), 30 * each))
    for row, text in zip(rows, passages.texts(rows), strict=True):
        case_id, plain = passages.case_ids[row], text.split()
        cited = {by_citation[c] for c in citations(text) if c in by_citation} - {case_id}
        if cited:
            other = min(cited)
            case = passages.cases[other]
            name = f"{case.name}, {case.citation} ({case.decided.year})"
            found["named"].append((name, row, other))
            found["name only"].append((case.name, row, other))
        if len(plain) >= 100:
            found["exact words"].append((" ".join(plain[30:55]), row, case_id))
            few = f"{passages.cases[case_id].name}: {' '.join(plain[40:45])}"
            found["name and words"].append((few, row, case_id))
            if len(opinions[case_id]) > 1:
                found["same case"].append((" ".join(plain[30:70]), row, case_id))
    return {kind: asked[:each] for kind, asked in found.items()}


def score(passages: Passages, search: Search, asked: dict, sample: np.ndarray) -> dict[str, float]:
    right = defaultdict(list)
    started = time.perf_counter()
    for text, _, case_id in asked["named"]:
        rows = search.rank(text, sample)[:RESULTS]
        right["itself"].append(any(passages.case_ids[row] == case_id for row in rows))
        citing = _citing(passages, rows, case_id)
        right["citing"].append(bool(citing))
        right["decisions"].append(len(citing))
    for text, _, case_id in asked["name only"]:
        rows = search.rank(text, sample)[:RESULTS]
        right["name only"].append(bool(_citing(passages, rows, case_id)))
    for kind in ("exact words", "name and words"):
        for text, asked_row, _ in asked[kind]:
            right[kind].append(asked_row in search.rank(text, sample)[:RESULTS])
    opinion_ids = np.array(passages.opinion_ids)
    for text, asked_row, case_id in asked["same case"]:
        others = sample & (opinion_ids != opinion_ids[asked_row])
        rows = search.rank(text, others)[:RESULTS]
        right["same case"].append(any(passages.case_ids[row] == case_id for row in rows))
    seconds = (time.perf_counter() - started) / sum(len(q) for q in asked.values())
    return {**{kind: np.mean(hits) for kind, hits in right.items()}, "seconds": seconds}


def _citing(passages: Passages, rows: list[int], case_id: str) -> set[str]:
    """The other decisions that cite this one in these passages."""
    cited = citations(passages.cases[case_id].citation)
    texts = zip(rows, passages.texts(rows), strict=True)
    return {passages.case_ids[row] for row, text in texts if cited & citations(text)} - {case_id}


def embed_sample(passages: Passages, sample: np.ndarray, embedder: Embedder) -> Vectors:
    rows = np.flatnonzero(sample)
    found = embedder.passages(with_headings(passages, rows))
    vectors = np.zeros((len(passages), found.shape[1]), np.float16)
    vectors[rows] = found
    return Vectors(np.array_split(vectors, 100), embedder)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=EMBEDDERS, default="granite-small")
    parser.add_argument("--reranker", choices=RERANKERS, default="ettin-32m")
    parser.add_argument("--batch", type=int, default=32, help="passages embedded at once")
    parser.add_argument("--each", type=int, default=100, help="questions of each kind")
    parser.add_argument("--sample", type=int, help="passages to embed and search; all if left out")
    parser.add_argument("--keywords-only", action="store_true")
    parser.add_argument("--rules", action="append", nargs="+", choices=CHANGES, default=[])
    args = parser.parse_args()

    passages, rng = Remembered(args.data), random.Random(0)
    asked = questions(passages, args.each, rng)
    sample = passages.allowed()
    if args.sample:
        sample = passages.allowed({case_id for kind in asked.values() for _, _, case_id in kind})
        sample[[row for kind in asked.values() for _, row, _ in kind]] = True
        more = max(0, args.sample - int(sample.sum()))
        sample[rng.sample(np.flatnonzero(~sample).tolist(), more)] = True
    keywords, vectors, reranker = Keywords.load(passages), None, None
    searches = {"keywords": Search(passages, keywords)}
    if not args.keywords_only:
        embedder = Embedder(args.model, args.batch)
        reranker = RememberedScores(Reranker(args.reranker))
        if args.sample:
            vectors = embed_sample(passages, sample, embedder)
        else:
            vectors = Vectors.load(passages, args.model, embedder)
        searches |= {
            "vectors": Search(passages, vectors=vectors, rules=Rules(citations_first=False)),
            "merged": Search(passages, keywords, vectors),
            "reranked": Search(passages, keywords, vectors, reranker),
        }
    for names in args.rules:
        rules = Rules(**{rule: value for name in names for rule, value in CHANGES[name].items()})
        searches[" ".join(names)] = Search(passages, keywords, vectors, reranker, rules)

    print("keywords" if args.keywords_only else f"{args.model}, {args.reranker}", end=", ")
    print(f"{sample.sum():,} passages")
    for name, search in searches.items():
        found = score(passages, search, asked, sample)
        print(f"{name:20}", *(f"{kind} {value:.3f} " for kind, value in found.items()), flush=True)


if __name__ == "__main__":
    main()
