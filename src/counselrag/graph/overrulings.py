"""Find which decisions the opinions call overruled: ``python -m counselrag.graph.overrulings``.

The rules read the clear sentences ("Smith, overruled by Jones"). A small model on this computer
reads the ones that only point back ("they are now overruled") and picks which decisions are meant.
Its answers are kept in ``data/graph/overrule_answers.jsonl``, so a run can stop and go on later.
The result is ``data/graph/overrulings.parquet``, which ``counselrag.graph.store`` loads. Every link
names both decisions. Sentences that leave out the later one ("long since overruled") were wrong
too often: outside the known pairs, 2 of the 9 that were read were right.

Until the test is registered, ``--without`` keeps the test decisions out: their own opinions are
not read, and sentences of other opinions about them are dropped before anything is counted.
"""

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Set
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .grammar import HERE, LOOK_BACK, claims, open_questions
from .mentions import Cited, Tokens, mentions, party_words, with_tokens
from .overrule import LETTERS, MODEL, OPTIONS, PROMPT, SYSTEM, ask
from .store import OVERRULINGS

RULES = "rules-3"  # stored with every row; raise it when the grammar changes
CUTOFF = 0.7  # how sure the model must be of a letter
HIDDEN = "(names a decision of the test part)"  # in place of evidence that nobody may read yet
COURT = frozenset({"majority", "plurality", "combined_unsplit", "unknown"})
_SPEAKER = {
    "majority": "the opinion of the Court", "plurality": "the opinion of the Court",
    "dissent": "a dissenting opinion", "concurrence": "a concurring opinion",
    "concur_dissent": "an opinion dissenting in part",
}  # fmt: skip
_WORDS = "(?i)overrul|no longer"


@dataclass(frozen=True)
class Opinion:
    opinion_id: str
    case_id: str
    type: str
    text: str
    cited: list[Cited]


@dataclass(frozen=True)
class Link:
    opinion_id: str  # the opinion that says so
    overruled: str
    overruling: str
    part: bool
    start: int  # the sentence, in the stored text
    end: int
    names: frozenset[str]  # every decision that the sentence names


@dataclass(frozen=True)
class Unclear:
    """A sentence that says something was overruled by a decision, but not what."""

    opinion_id: str
    overruling: str
    start: int
    end: int
    speaker: str
    sentence: str
    passage: str
    choices: tuple[str, ...]  # what the letters A, B and so on stand for. Test decisions are "".
    names: frozenset[str]  # every decision that the passage names

    @property
    def key(self) -> str:
        words = f"{SYSTEM}|{OPTIONS}|{self.speaker}|{self.passage}|{self.sentence}"
        return hashlib.sha1(words.encode()).hexdigest()[:20]


def short_name(name: str, year: int) -> str:
    """ "MOORE, SHERIFF v. ILLINOIS CENTRAL RAILROAD CO." as "Moore v. Illinois Central (1941)"."""
    parties = re.split(r"\s+v(?:s|ersus)?\.?\s+", name, flags=re.I)[:2]
    parties = [re.sub(r"(?i),.*| et (?:al|ux|vir)\b.*", "", x).strip().title() for x in parties]
    return f"{' v. '.join(parties)} ({year})"


def read(
    opinion: Opinion, cases: dict[str, tuple[str, date]], masked: bool = False
) -> tuple[list[Link], list[Unclear]]:
    """What one opinion says. ``cases`` has the name and date of every decision.

    ``masked`` calls them "Decision 1", "Decision 2" and so on, so that a model cannot answer from
    what it remembers about a famous case.
    """
    names = {x.case_id: cases[x.case_id][0] for x in opinion.cited}
    tokens = with_tokens(opinion.text, mentions(opinion.text, opinion.cited, names))
    court = opinion.type in COURT
    everyone = dict.fromkeys([opinion.case_id, *tokens.cases])
    if masked:
        labels = {x: f"Decision {n}" for n, x in enumerate(everyone)}
    else:
        labels = {x: short_name(cases[x][0], cases[x][1].year) for x in everyone}

    def case(number: int) -> str:
        return opinion.case_id if number == HERE else tokens.cases[number]

    def possible(number: int, by: str) -> bool:
        """An opinion cannot report what a later decision did, and nobody overrules the future."""
        overruled, overruling, today = (cases[x][1] for x in (case(number), by, opinion.case_id))
        return case(number) != opinion.case_id and overruled < overruling <= today

    def named(first: int, last: int) -> frozenset[str]:
        return frozenset(case(int(n)) for n in re.findall(r"§(\d+)§", tokens.text[first:last]))

    links = {
        Link(
            opinion.opinion_id,
            case(x.overruled),
            case(x.by),
            x.part,
            *tokens.span(x.start, x.end),
            named(x.start, x.end),
        )
        for x in claims(tokens.text, court)
        if possible(x.overruled, case(x.by))
    }
    unclear = []
    # Unclear sentences in separate opinions were tried too. They were 2,000 more questions, and
    # reached 2 of the 88 development cases.
    for x in open_questions(tokens.text, court) if court else ():
        by = case(x.by)
        choices = tuple(dict.fromkeys(case(n) for n in x.numbers if possible(n, by)))
        choices = choices[-len(LETTERS) :]
        if not choices:
            continue
        lettered = labels | {
            y: f"[{letter}] {labels[y]}" for letter, y in zip(LETTERS, choices, strict=False)
        }
        unclear.append(
            Unclear(
                opinion.opinion_id, by, *tokens.span(x.start, x.end),
                f"{_SPEAKER.get(opinion.type, 'an opinion')} in {labels[opinion.case_id]}",
                _named(tokens, x.start, x.end, lettered),
                _passage(tokens, x.start, x.end, lettered),
                choices,
                named(max(0, x.start - LOOK_BACK), x.end + 300),
            )
        )  # fmt: skip
    return sorted(links, key=lambda x: (x.start, x.overruled, x.overruling)), unclear


def _named(tokens: Tokens, start: int, end: int, labels: dict[str, str]) -> str:
    """A piece of the text, with names in place of tokens."""
    return re.sub(r"§(\d+)§", lambda m: labels[tokens.cases[int(m[1])]], tokens.text[start:end])


def _passage(tokens: Tokens, start: int, end: int, labels: dict[str, str]) -> str:
    """The sentence between ** and **, and its surroundings."""
    first, last = max(0, start - LOOK_BACK), min(len(tokens.text), end + 300)
    if first:
        first = tokens.text.index(" ", first, start) + 1  # not half a word
    if last < len(tokens.text):
        last = tokens.text.rindex(" ", end - 1, last)
    before, after = (_named(tokens, *x, labels) for x in ((first, start), (end, last)))
    return f"{before}**{_named(tokens, start, end, labels)}**{after}"


def settle(
    links: Iterable[Link],
    unclear: Iterable[Unclear],
    answers: dict[str, dict[str, float]],
    model: str = MODEL,
) -> list[dict]:
    """One row for each opinion and pair of decisions: a clear sentence if there is one."""
    best: dict[tuple, dict] = {}

    def add(x: Link | Unclear, overruled: str, scope: str, chance: float, source: str) -> None:
        key = (x.opinion_id, overruled, x.overruling)
        old = best.get(key)
        if not old or chance > old["confidence"]:
            best[key] = {
                "overruled": overruled, "overruling": x.overruling, "opinion_id": x.opinion_id,
                "start": x.start, "end": x.end, "confidence": chance, "extractor": source,
                "names": x.names,
            }  # fmt: skip
        # One sentence may say "we overrule it", and the next "to the extent that ...".
        best[key]["scope"] = "part" if old and old["scope"] == "part" else scope

    for x in links:
        add(x, x.overruled, "part" if x.part else "unclear", 1.0, RULES)
    for x in unclear:
        for letter, chance in answers[x.key].items():
            place = LETTERS.index(letter)
            if chance >= CUTOFF and place < len(x.choices) and x.choices[place]:
                add(x, x.choices[place], "unclear", chance, f"{model}+{PROMPT}")
    return [best[key] for key in sorted(best)]


def load(data: Path) -> tuple[list[Opinion], dict[str, tuple[str, date]]]:
    with duckdb.connect() as db:
        db.execute("set enable_progress_bar = false")
        files = {
            "m": str(data / "graph" / "mentions.parquet"),
            "o": str(data / "clean" / "opinions.parquet"),
        }
        cases = {
            case_id: (name, decided)
            for case_id, name, decided in db.execute(
                "select case_id, name, decided from read_parquet($p)",
                {"p": str(data / "graph" / "cases.parquet")},
            ).fetchall()
        }
        cited = defaultdict(list)
        for opinion_id, *place in db.execute(
            """select opinion_id, start, "end", cited, coalesce(name, '') from read_parquet($m)
               where cited is not null order by all""",
            {"m": files["m"]},
        ).fetchall():
            cited[opinion_id].append(Cited(*place))
        rows = db.execute(
            """select opinion_id, scdb_id, type, text from read_parquet($o)
               where regexp_matches(text, $words) order by opinion_id""",
            {"o": files["o"], "words": _WORDS},
        ).fetchall()
    return [Opinion(*row, cited[row[0]]) for row in rows if row[0] in cited], cases


def find(
    opinions: list[Opinion],
    cases: dict,
    workers: int,
    held_out: Set[str],
    masked: bool = False,
) -> tuple[list[Link], list[Unclear]]:
    """Everything the opinions say. The opinions of decisions in ``held_out`` are not read, and no
    link to or from those decisions is kept."""
    opinions = [x for x in opinions if x.case_id not in held_out]
    parts = [opinions[i :: workers * 8] for i in range(workers * 8)]
    jobs = [(part, {x: cases[x] for x in _needed(part)}, masked) for part in parts if part]
    if workers == 1:
        found = [_read_part(job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(_read_part, jobs))
    links = [x for part, _ in found for x in part if not {x.overruled, x.overruling} & held_out]
    # The model sees the passage as it is. Without the name of a test decision, a sentence about it
    # would look like a sentence about its neighbour. Picking a test decision has no effect.
    unclear = [
        replace(x, choices=tuple("" if y in held_out else y for y in x.choices))
        for _, part in found
        for x in part
        if x.overruling not in held_out and not held_out.issuperset(x.choices)
    ]
    return (
        sorted(links, key=lambda x: (x.opinion_id, x.start, x.overruled, x.overruling)),
        sorted(unclear, key=lambda x: (x.opinion_id, x.start)),
    )


def _needed(opinions: list[Opinion]) -> set[str]:
    return {y.case_id for x in opinions for y in x.cited} | {x.case_id for x in opinions}


def _read_part(job: tuple[list[Opinion], dict, bool]) -> tuple[list[Link], list[Unclear]]:
    opinions, cases, masked = job
    found = [read(x, cases, masked) for x in opinions]
    return [x for links, _ in found for x in links], [x for _, unclear in found for x in unclear]


def answer(
    unclear: list[Unclear], file: Path, model: str, ask: Callable = ask, seconds: float = 1e9
) -> dict[str, dict[str, float]]:
    """Ask about every sentence that has no stored answer yet. Stops after ``seconds``."""
    known = {}
    if file.exists():
        lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):  # cut off when a run was stopped
            lines.pop()
            file.write_text("".join(lines), encoding="utf-8")
        for row in map(json.loads, lines):
            if row["model"] == model:
                known[row["key"]] = row["answer"]
    start = time.monotonic()
    with file.open("a", encoding="utf-8", buffering=1) as out:
        for x in unclear:
            if x.key in known:
                continue
            if time.monotonic() - start > seconds:
                break
            known[x.key] = ask(x.passage, x.speaker, x.sentence, model)
            out.write(json.dumps({"key": x.key, "model": model, "answer": known[x.key]}) + "\n")
    return known


def calls(words: str, opinion: Opinion, cases: dict, held_out: Set[str]) -> bool:
    """Whether the words may call one of the held-out decisions that the opinion cites by its
    short name, as in "the Beta rule"."""
    said = set(re.findall(r"[A-Z]+", re.sub(r"['’]", "", words).upper()))
    secret = (cases[y.case_id][0] for y in opinion.cited if y.case_id in held_out)
    return any(said & party_words(name) for name in secret)


def read_held_out(file: Path, cases: Iterable[str]) -> set[str]:
    """One decision on each line. Some ids have spaces in them, such as "cite:700 U.S. 1"."""
    found = {line.strip() for line in file.read_text("utf-8").splitlines()} - {""}
    if not found.intersection(cases):
        raise ValueError(f"no line of {file} is the id of a decision")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=1e9, help="stop asking after this long")
    parser.add_argument(
        "--masked", action="store_true",
        help='show the model "Decision 1" instead of names, and write overrulings_masked.parquet',
    )  # fmt: skip
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--without", type=Path, help="file with a decision id on each line")
    which.add_argument("--everything", action="store_true", help="only after registration")
    args = parser.parse_args()
    graph = args.data / "graph"
    opinions, cases = load(args.data)
    held_out = read_held_out(args.without, cases) if args.without else set()
    skipped = sum(x.case_id in held_out for x in opinions)
    links, unclear = find(opinions, cases, args.workers, held_out, args.masked)
    print(f"{len(opinions) - skipped} opinions read, {skipped} skipped")
    print(f"{len(links)} clear statements, {len(unclear)} questions")
    answers = answer(unclear, graph / "overrule_answers.jsonl", args.model, seconds=args.seconds)
    if left := sum(x.key not in answers for x in unclear):
        raise SystemExit(f"{left} not asked yet. Run this again to go on.")
    by_id = {x.opinion_id: x for x in opinions}
    rows = settle(links, unclear, answers, args.model)
    for row in rows:
        opinion = by_id[row["opinion_id"]]
        words = " ".join(opinion.text[row["start"] : row["end"]].split())
        secret = held_out & row.pop("names") or calls(words, opinion, cases, held_out)
        row["evidence"] = HIDDEN if secret else words
    out = graph / ("overrulings_masked.parquet" if args.masked else "overrulings.parquet")
    pq.write_table(pa.Table.from_pylist(rows, OVERRULINGS), out)
    pairs = {(row["overruled"], row["overruling"]) for row in rows}
    print(f"{len(rows)} rows about {len(pairs)} pairs of decisions")


if __name__ == "__main__":
    main()
