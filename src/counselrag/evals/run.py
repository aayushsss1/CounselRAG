"""Ask a model benchmark questions: ``python -m counselrag.evals.run --questions FILE ...``.

Every answer is written at once to ``data/runs``, with all that the model read and wrote. A run
that was stopped goes on where it was, but only with the same code, questions, data and model. It
asks those questions again to which the model server gave no reply.
``counselrag.evals.report`` scores the answers afterwards.
"""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from ..agent import loop
from ..agent.lookup import lookup
from ..agent.models import Local
from ..agent.toolbox import Toolbox
from ..graph.store import Graph
from ..graph.tools import GraphTools
from .questions import INSTRUCTIONS, OUTCOMES

LOOKUP = "lookup"  # no model
_FAILURES = 3  # in a row, and the run stops, because then it is not about the question


def read_lines(file: Path) -> list[dict]:
    """Not ``splitlines``, which also splits at rare characters inside a text."""
    return [json.loads(line) for line in file.read_text("utf-8").split("\n") if line]


def read_questions(file: Path, test: bool) -> list[dict]:
    questions = read_lines(file)
    if not test and any(q["part"] == "test" for q in questions):
        raise SystemExit("These are test questions. They are for the one registered run (--test).")
    return questions


def finished(file: Path, settings: dict) -> tuple[set[str], set[str]]:
    """The questions that were answered already, with the same settings, and those that got no
    reply. The second are taken out of the file, to be asked again."""
    if not file.exists():
        return set(), set()
    text = file.read_text("utf-8")
    whole = text[: text.rfind("\n") + 1]  # it may have been stopped in the middle of a line
    records = [json.loads(line) for line in whole.split("\n") if line]
    for x in records:
        if changed := [k for k in settings if x["settings"].get(k) != settings[k]]:
            raise SystemExit(f"{file} was made with another {changed[0]}. Move it or use --out.")
    good = [x for x in records if not x.get("error")]
    if whole != text or len(good) < len(records):
        new = file.with_suffix(".new")  # a crash while writing must not lose the answers
        new.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in good), "utf-8")
        new.replace(file)
    done = {x["id"] for x in good}
    return done, {x["id"] for x in records} - done


def _hash(*parts: bytes | str) -> str:
    whole = hashlib.sha256()
    for part in parts:
        whole.update(part if isinstance(part, bytes) else part.encode())
    return whole.hexdigest()[:12]


def hash_of(file: Path) -> str:
    return _hash(file.read_bytes())


def fingerprints(data: Path, questions: Path, condition: str, embedder: str) -> dict[str, str]:
    """What an answer depends on besides the model: the code with all its words, the questions
    and the data."""
    package = Path(__file__).parents[1]
    code = [
        f
        for x in ("agent", "graph", "ingest", "retrieve")
        for f in sorted((package / x).glob("*.py"))
    ]
    code.append(package / "evals" / "questions.py")
    found = {
        "code": _hash(*(x.read_bytes() for x in code)),
        "questions": hash_of(questions),
    }
    if condition != loop.CLOSED:
        tables = [data / "graph" / f"{x}.parquet" for x in ("cases", "cites", "overrulings")]
        found["graph"] = _hash(*(x.read_bytes() for x in tables))
        indexes = [data / "passages" / x for x in ("keywords", f"vectors/{embedder}")]
        found["search"] = _hash(*((x / "made_from.json").read_bytes() for x in indexes))
    return found


def up_to_date(folder: Path) -> Path:
    """The graph file, unless a table was made anew after it. It would lack what is new."""
    file = folder / "benchmark.lbug"
    tables = [folder / f"{x}.parquet" for x in ("cases", "cites", "overrulings")]
    if any(x.exists() and x.stat().st_mtime > file.stat().st_mtime for x in tables):
        raise SystemExit("The graph is older than its tables. Run counselrag.graph.store again.")
    return file


def ask_all(questions: list[dict], ask, settings: dict, out) -> int:
    """Returns how many questions got no reply."""
    failures = without = 0
    for question in questions:
        run = ask(question)
        record = {"id": question["id"], "settings": settings, **asdict(run)}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{question['id']}: {run.calls} calls{run.error and ', no reply'}", flush=True)
        failures = failures + 1 if run.error else 0
        without += bool(run.error)
        if failures == _FAILURES:
            raise SystemExit(f"No reply to {failures} questions in a row: {run.error}")
    return without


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
    if args.condition == LOOKUP:  # it knows nothing about other questions
        questions = [q for q in questions if q["type"] != "outcome"]
    model = None if args.condition == LOOKUP else Local(args.model, args.think)
    settings = {"condition": args.condition, "prompt": loop.PROMPT}
    settings |= model.settings if model else {}
    settings |= fingerprints(args.data, args.questions, args.condition, args.embedder)
    if args.condition != loop.CLOSED:
        settings |= {"embedder": args.embedder, "reranker": args.reranker}
    name = f"-{re.sub(r'[^a-zA-Z0-9.]+', '-', args.model)}{'-think' * args.think}" if model else ""
    folder = args.out or args.data / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{args.questions.stem}-{args.condition}{name}.jsonl"
    done, failed = finished(file, settings)

    graph = search = toolbox = None
    if args.condition != loop.CLOSED:
        from ..retrieve.search import Search  # needs PyTorch

        graph = GraphTools(Graph(up_to_date(args.data / "graph")))
        search = Search.open(args.data, args.embedder, args.reranker)
        if model:
            toolbox = Toolbox(args.condition, graph, search)

    def ask(question: dict) -> loop.Run:
        if model is None:
            return loop.Run(lookup(question["question"], graph, search))
        schema = loop.OVERRULING
        if question["type"] == "outcome":
            schema = loop.outcome(sorted(set(OUTCOMES.values())))
        text = question["question"]
        return loop.answer(text, INSTRUCTIONS, args.condition, model, toolbox, schema)

    with file.open("a", encoding="utf-8") as out:
        left = [q for q in questions if q["id"] not in done]
        left.sort(key=lambda q: q["id"] in failed)  # these last, or they could block the others
        without = ask_all(left, ask, settings, out)
    print(f"{file}: {len(questions)} questions, {len(done)} were there before")
    if without:
        print(f"{without} got no reply and count as unanswered. Run this again to ask them again.")


if __name__ == "__main__":
    main()
