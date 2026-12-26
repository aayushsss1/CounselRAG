"""Try each part of the search on neutral questions: ``python -m counselrag.retrieve.check_search``.

The questions are made from the opinions by a fixed rule. None is about whether a decision still
stands. The numbers are the share of questions with a right passage among the four returned:

- *itself*: given a decision's name, citation and year, a passage of that decision
- *citing*: for the same question, a passage in which another decision cites it
- *name only*: given just the name, a passage in which another decision cites it
- *exact words*: given 25 words in a row, the passage they come from
- *same case*: given 40 words of one opinion, a passage of another opinion in that case

``--sample`` embeds and searches only some of the passages. That is easier than searching all,
so such numbers can compare models but do not say how good the search is.
"""

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .keywords import Keywords
from .models import EMBEDDERS, RERANKERS, Embedder, Reranker
from .search import RESULTS, Search
from .store import Passages
from .vectors import Vectors, with_headings
from .words import citations


def questions(passages: Passages, each: int, rng: random.Random) -> dict[str, list[tuple]]:
    """For each kind: the text, and the row or the decision that is asked for."""
    by_citation = {c: i for i, case in passages.cases.items() for c in citations(case.citation)}
    opinions = defaultdict(set)
    for case_id, opinion_id in zip(passages.case_ids, passages.opinion_ids, strict=True):
        opinions[case_id].add(opinion_id)
    found = {"named": [], "name only": [], "exact words": [], "same case": []}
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
            if len(opinions[case_id]) > 1:
                found["same case"].append((" ".join(plain[30:70]), row, case_id))
    return {kind: asked[:each] for kind, asked in found.items()}


def score(passages: Passages, search: Search, asked: dict, sample: np.ndarray) -> dict[str, float]:
    right = defaultdict(list)
    started = time.perf_counter()
    for text, _, case_id in asked["named"]:
        rows = search.rank(text, sample)[:RESULTS]
        right["itself"].append(any(passages.case_ids[row] == case_id for row in rows))
        right["citing"].append(_cites(passages, rows, case_id))
    for text, _, case_id in asked["name only"]:
        rows = search.rank(text, sample)[:RESULTS]
        right["name only"].append(_cites(passages, rows, case_id))
    for text, asked_row, _ in asked["exact words"]:
        right["exact words"].append(asked_row in search.rank(text, sample)[:RESULTS])
    opinion_ids = np.array(passages.opinion_ids)
    for text, asked_row, case_id in asked["same case"]:
        others = sample & (opinion_ids != opinion_ids[asked_row])
        rows = search.rank(text, others)[:RESULTS]
        right["same case"].append(any(passages.case_ids[row] == case_id for row in rows))
    seconds = (time.perf_counter() - started) / sum(len(q) for q in asked.values())
    return {**{kind: np.mean(hits) for kind, hits in right.items()}, "seconds": seconds}


def _cites(passages: Passages, rows: list[int], case_id: str) -> bool:
    others = [row for row in rows if passages.case_ids[row] != case_id]
    cited = citations(passages.cases[case_id].citation)
    return any(cited & citations(text) for text in passages.texts(others))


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
    parser.add_argument("--each", type=int, default=100, help="questions of each kind")
    parser.add_argument("--sample", type=int, help="passages to embed and search; all if left out")
    args = parser.parse_args()

    passages, rng = Passages(args.data), random.Random(0)
    asked = questions(passages, args.each, rng)
    embedder, reranker = Embedder(args.model), Reranker(args.reranker)
    if args.sample:
        needed = {case_id for kind in asked.values() for _, _, case_id in kind}
        sample = passages.allowed(needed)
        sample[[row for kind in asked.values() for _, row, _ in kind]] = True
        more = max(0, args.sample - int(sample.sum()))
        sample[rng.sample(np.flatnonzero(~sample).tolist(), more)] = True
        vectors = embed_sample(passages, sample, embedder)
    else:
        sample = passages.allowed()
        vectors = Vectors.load(passages, args.model, embedder)
    keywords = Keywords.load(passages)
    print(f"{args.model}, {args.reranker}, {sample.sum():,} passages")
    for name, search in {
        "keywords": Search(passages, keywords),
        "vectors": Search(passages, vectors=vectors, citations_first=False),
        "merged": Search(passages, keywords, vectors),
        "reranked": Search(passages, keywords, vectors, reranker),
    }.items():
        found = score(passages, search, asked, sample)
        print(f"{name:9}", *(f"{kind} {value:.2f} " for kind, value in found.items()), flush=True)


if __name__ == "__main__":
    main()
