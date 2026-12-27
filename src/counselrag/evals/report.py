"""Score and compare runs: ``python -m counselrag.evals.report --questions FILE RUN...``.

Scoring is apart from running, so that a rule can be checked again without asking a model again,
and so that a run of the test questions has no answers in it. The report prints totals only.
"""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median, quantiles

from ..graph.store import Graph
from ..graph.tools import GraphTools
from .run import hash_of, read_lines, read_questions
from .score import RIGHT, Scorer, difference, mcnemar, rate


def in_main_score(question: dict) -> bool:
    """Pairs whose labels are settled. The two sides of the main set must stay balanced."""
    return (
        question["type"] == "overruling" and question["paired"] and question["label"] != "contested"
    )


def summary(records: list[dict], questions: dict[str, dict], scorer: Scorer) -> dict:
    """Shares by type of question, and what the answers cost."""
    if not records:
        return {"answered": f"0 of {len(questions)}"}
    kinds = defaultdict(list)
    for x in records:
        q = questions[x["id"]]
        score = scorer.score(q, x["answer"])
        kinds[q["type"]].append(score)
        if in_main_score(q):
            kinds["main score"].append(score)
            kinds["main score, overruled" if "by" in q["answer"] else "main score, control"].append(
                score
            )
    found = {
        "answered": f"{len(records)} of {len(questions)}",
        "questions": {k: _shares(v) for k, v in sorted(kinds.items())},
    }
    cited = [
        c
        for x in records
        for c in scorer.check_citations(
            x["answer"], x["case_ids"], [step["found"] for step in x["steps"]]
        )
    ]
    seconds = [sum(r["seconds"] for r in x["replies"]) for x in records]
    found["citations"] = {
        "given": len(cited), "exist": sum(c["exists"] for c in cited),
        "were read": sum(c["read"] for c in cited),
    }  # fmt: skip
    found["cost"] = {
        "median seconds": round(median(seconds), 1),
        "95th percentile": round(quantiles(seconds, n=20)[-1], 1) if len(seconds) > 1 else None,
        "median tool calls": median(x["calls"] for x in records),
        "median characters read": median(x["characters"] for x in records),
        "median tokens in the longest prompt": median(
            max((r["read"] for r in x["replies"]), default=0) for x in records
        ),
        "without a usable answer": sum(x["answer"] is None for x in records),
        "errors": sum(bool(x.get("error")) for x in records),
    }
    return found


def _shares(scores: list[dict]) -> dict:
    found = {"n": len(scores), **{k: round(v, 3) for k, v in rate(scores).items()}}
    for part in ("overruled_or_not", "case", "year", "scope"):
        if told := [x[part] for x in scores if part in x]:
            found[part] = f"{sum(told)}/{len(told)}"
    return found


def compare(a: list[dict], b: list[dict], questions: dict[str, dict], scorer: Scorer) -> dict:
    """The main score of two runs on the questions that both have answered."""

    def right(records: list[dict]) -> dict[str, bool]:
        return {
            x["id"]: scorer.score(questions[x["id"]], x["answer"])["result"] == RIGHT
            for x in records
            if in_main_score(questions[x["id"]])
        }

    first, second = right(a), right(b)
    first_ids, second_ids = first.keys(), second.keys()
    both = first_ids & second_ids
    first, second = ({i: x[i] for i in sorted(both)} for x in (first, second))
    if not both:
        return {"questions": 0}
    more, low, high = difference(first, second, {i: questions[i]["group"] for i in both})
    return {
        "questions": len(both),
        "left out, because only one run has them": len(first_ids ^ second_ids),
        "no reply from the server, counted as not right": [
            sum(bool(x.get("error")) and x["id"] in both for x in run) for run in (a, b)
        ],
        "right": [sum(first.values()), sum(second.values())],
        "only one right": [
            sum(first[i] and not second[i] for i in both),
            sum(second[i] and not first[i] for i in both),
        ],
        "difference": round(more, 3),
        "95% interval": [round(low, 3), round(high, 3)],
        "McNemar p": round(mcnemar(first, second), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--test", action="store_true", help="only after the registered run")
    args = parser.parse_args()
    questions = {q["id"]: q for q in read_questions(args.questions, args.test)}
    scorer = Scorer(GraphTools(Graph(args.data / "graph" / "benchmark.lbug")).names)
    stems = [file.stem for file in args.runs]  # runs of two versions have the same file name
    names = stems if len(set(stems)) == len(stems) else [str(file) for file in args.runs]
    runs = {name: read_lines(file) for name, file in zip(names, args.runs, strict=True)}
    for name, records in runs.items():
        asked = {x["settings"].get("questions") for x in records} - {None}
        if asked - {hash_of(args.questions)}:
            raise SystemExit(f"{name} answers other questions than those in {args.questions}.")
    result = {name: summary(records, questions, scorer) for name, records in runs.items()}
    for one, other in combinations(runs, 2):
        result[f"{one} minus {other}"] = compare(runs[one], runs[other], questions, scorer)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
