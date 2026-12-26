"""Score the overruling links on development cases: ``python -m counselrag.evals.extraction``.

This is checkpoint 1. It reads the development part of the key only. Links that the key lacks
are not wrong by themselves, since the official table is not complete, so they are written to
``data/graph/to_judge.jsonl`` for somebody to read. Passages that name a test decision stay hidden.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from math import sqrt
from pathlib import Path

import pyarrow.parquet as pq

from ..graph.overrulings import HIDDEN, read_held_out
from .held_out import NAME

Pair = tuple[str, str]


def interval(right: int, total: int) -> tuple[float, float]:
    """The 95% Wilson interval of a share."""
    if not total:
        return 0.0, 1.0
    z, share = 1.96, right / total
    middle = share + z * z / (2 * total)
    spread = z * sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return round((middle - spread) / scale, 3), round((middle + spread) / scale, 3)


def share(right: int, total: int) -> dict:
    return {
        "right": right, "of": total, "share": round(right / total, 3) if total else None,
        "interval": interval(right, total),
    }  # fmt: skip


def score(rows: Iterable[dict], key: list[dict], owner: dict[str, str]) -> tuple[dict, set[Pair]]:
    """``owner`` has the decision each opinion belongs to. Also returns the pairs to judge."""
    if any(x["part"] != "dev" for x in key):
        raise ValueError("only development cases may be scored here")
    by = {x["case_id"]: set(x["by"]) for x in key}
    found: dict[Pair, set[str]] = defaultdict(set)  # by the rules, the model or both
    own = set()
    for row in rows:
        pair = row["overruled"], row["overruling"]
        found[pair].add("rules" if row["extractor"].startswith("rules") else "model")
        if owner[row["opinion_id"]] == row["overruling"]:
            own.add(pair)
    listed = {(case, other) for case, other in found if other in by.get(case, ())}
    sources = Counter(
        ("in the key" if pair in listed else "to judge", " and ".join(sorted(source, reverse=True)))
        for pair, source in found.items()
    )
    return {
        "development cases found": share(len({case for case, _ in listed}), len(by)),
        "of these, in the overruling opinion itself": len({case for case, _ in listed & own}),
        "pairs": {f"{where}, found by {who}": n for (where, who), n in sorted(sources.items())},
    }, found.keys() - listed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--key", type=Path, required=True, help="folder of the sealed key")
    parser.add_argument("--table", default="overrulings.parquet", help="in data/graph")
    args = parser.parse_args()
    lines = (args.key / "overruled.jsonl").read_text("utf-8").splitlines()
    key = [x for x in map(json.loads, lines) if x["part"] == "dev"]
    opinions = pq.read_table(
        args.data / "clean" / "opinions.parquet", columns=["opinion_id", "scdb_id"]
    )
    owner = dict(zip(*(column.to_pylist() for column in opinions.columns), strict=True))
    held_out = read_held_out(args.key / NAME, owner.values())
    rows = pq.read_table(args.data / "graph" / args.table).to_pylist()
    if any(row["overruled"] in held_out or row["overruling"] in held_out for row in rows):
        raise SystemExit("The table contains test decisions. Build it with --without.")
    result, to_judge = score(rows, key, owner)
    result["to judge, but not to be read yet"] = len(
        to_judge - {(x["overruled"], x["overruling"]) for x in rows if x["evidence"] != HIDDEN}
    )
    print(json.dumps(result, indent=2))
    with (args.data / "graph" / "to_judge.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            if (row["overruled"], row["overruling"]) in to_judge:
                out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
