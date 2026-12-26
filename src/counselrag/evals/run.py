"""Ask a model benchmark questions: ``python -m counselrag.evals.run --questions FILE ...``.

Every answer is written at once to ``data/runs``, with all that the model read and wrote. A run
that was stopped goes on where it was, but only with the same model, settings and prompt.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..agent import loop
from ..agent.lookup import lookup
from ..agent.models import Local
from ..agent.toolbox import Toolbox
from ..graph.store import Graph
from ..graph.tools import GraphTools
from .questions import INSTRUCTIONS, OUTCOMES
from .score import Scorer

LOOKUP = "lookup"  # no model


def read_questions(file: Path, test: bool) -> list[dict]:
    questions = [json.loads(line) for line in file.read_text("utf-8").splitlines()]
    if not test and any(q["part"] == "test" for q in questions):
        raise SystemExit("These are test questions. They are for the one registered run (--test).")
    return questions


def finished(file: Path, settings: dict) -> set[str]:
    """The questions that were answered already, with the same settings."""
    if not file.exists():
        return set()
    lines = file.read_text("utf-8").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):  # it was stopped in the middle of a line
        file.write_text("".join(lines[:-1]), "utf-8")
        lines.pop()
    records = [json.loads(line) for line in lines]
    if any(x["settings"] != settings for x in records):
        raise SystemExit(f"{file} was made with other settings. Move it away or use --out.")
    return {x["id"] for x in records}


def up_to_date(folder: Path) -> Path:
    """The graph file, unless a table was made anew after it. It would lack what is new."""
    file = folder / "benchmark.lbug"
    tables = [folder / f"{x}.parquet" for x in ("cases", "cites", "overrulings")]
    if any(x.exists() and x.stat().st_mtime > file.stat().st_mtime for x in tables):
        raise SystemExit("The graph is older than its tables. Run counselrag.graph.store again.")
    return file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--condition", choices=[*loop.ALL, LOOKUP], required=True)
    parser.add_argument("--model", default="qwen3.5:4b", help="a model in Ollama")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, help="data/runs if left out")
    parser.add_argument("--embedder", default="granite-small")
    parser.add_argument("--reranker", default="ettin-32m")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--test", action="store_true", help="only for the registered run")
    args = parser.parse_args()

    questions = read_questions(args.questions, args.test)[: args.limit]
    model = Local(args.model, args.think)
    settings = {"condition": args.condition, "prompt": loop.PROMPT}
    if args.condition != LOOKUP:
        settings |= model.settings
    if args.condition != loop.CLOSED:
        settings |= {"embedder": args.embedder, "reranker": args.reranker}
    name = "" if args.condition == LOOKUP else f"-{args.model.replace(':', '-')}"
    folder = args.out or args.data / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{args.questions.stem}-{args.condition}{name}{'-think' * args.think}.jsonl"
    done = finished(file, settings)

    graph = GraphTools(Graph(up_to_date(args.data / "graph")))
    scorer = Scorer(graph.names)
    search = toolbox = None
    if args.condition != loop.CLOSED:
        from ..retrieve.search import Search  # needs PyTorch

        search = Search.open(args.data, args.embedder, args.reranker)
        if args.condition != LOOKUP:
            toolbox = Toolbox(args.condition, graph, search)
    results = Counter()
    with file.open("a", encoding="utf-8") as out:
        for question in questions:
            if question["id"] in done:
                continue
            if args.condition == LOOKUP:
                run = loop.Run(lookup(question["question"], graph, search))
            else:
                schema = loop.OVERRULING
                if question["type"] == "outcome":
                    schema = loop.outcome(sorted(set(OUTCOMES.values())))
                run = loop.answer(
                    question["question"], INSTRUCTIONS, args.condition, model, toolbox, schema
                )
            score = scorer.score(question, run.answer)
            texts = [x["found"] for x in run.steps]
            record = {
                "id": question["id"], "settings": settings, "score": score,
                "citations": scorer.check_citations(run.answer, run.case_ids, texts),
                **asdict(run),
            }  # fmt: skip
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            results[score["result"]] += 1
            print(f"{question['id']}: {score['result']}, {run.calls} calls", flush=True)
    print(f"{file}: {dict(results)}, {len(done)} were there before")


if __name__ == "__main__":
    main()
