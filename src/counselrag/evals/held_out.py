"""List the decisions the extractor must not touch: ``python -m counselrag.evals.held_out``.

These are the overruled decisions, overruling decisions and controls of the test part. The list
gives the split away, so it is written beside the sealed key and never into the repository.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import duckdb

from ..graph.build import keys

NAME = "held_out.txt"


def held_out(key: list[dict], controls: list[dict], cases: dict[str, list[str]]) -> set[str]:
    """``cases`` has the citations of every decision in the graph."""
    owners = defaultdict(set)
    for case_id, citations in cases.items():
        for cite in keys(citations):
            owners[cite].add(case_id)

    def ids(cite: str) -> set[str]:
        return {cite, *(x for parts in keys([cite]) for x in owners[parts])}

    test = [x for x in key if x["part"] != "dev"]
    dev = {name for x in key if x["part"] == "dev" for name in (x["case_id"], x["cite"])}
    found = {x["case_id"] for x in test} | {by for x in test for by in x["by"]}
    for x in test:
        found |= ids(x["cite"])
    for x in controls:
        if x["overruled"] not in dev:
            found |= ids(x["control"])
    # A decision that settles a development case is known already.
    return found - dev - {by for x in key if x["part"] == "dev" for by in x["by"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--key", type=Path, required=True, help="folder of the sealed key")
    args = parser.parse_args()

    def read(name: str) -> list[dict]:
        return [json.loads(x) for x in (args.key / name).read_text("utf-8").splitlines()]

    cases = dict(
        duckdb.execute(
            "select case_id, citations from read_parquet($p)",
            {"p": str(args.data / "graph" / "cases.parquet")},
        ).fetchall()
    )
    found = held_out(read("overruled.jsonl"), read("controls.jsonl"), cases)
    (args.key / NAME).write_text("".join(f"{x}\n" for x in sorted(found)), "utf-8")
    print(f"{len(found)} decisions held out")


if __name__ == "__main__":
    main()
