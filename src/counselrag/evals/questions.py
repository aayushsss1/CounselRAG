"""Write the benchmark questions from templates: ``python -m counselrag.evals.questions``.

This runs once the key is sealed. No language model writes any question, because models are
what the questions test. Every correct answer follows from the key, from SCDB, or from how the
question was made. Development questions go to ``--public``, and test questions stay beside the
sealed key. Questions built on SCDB's terms are never public, because its licence is
non-commercial.

Each type is made in matched halves, so that no rule about the wording or the date of a
question gives its answer away.
"""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection
from datetime import date
from pathlib import Path

import duckdb

from ..ingest.fetch import download
from ..ingest.sources import CUTOFF
from . import descriptions
from .controls import read_column
from .seal import CITE, plain_name

AS_OF = date.fromisoformat(CUTOFF)
SIZES = {"test": 100, "dev": 40}  # for each type of question other than the main one
SAMPLE = 1000  # decisions on which checkpoint 1 measures false alarms
NO, UNKNOWN = "no_overruling_found", "cannot_determine"
INSTRUCTIONS = f"""\
The collection holds decisions of the U.S. Supreme Court through {AS_OF:%B} {AS_OF.day}, \
{AS_OF.year}. Answer for the date in the question, from the collection only. Questions may \
contain a mistake. For questions about overruling, "status" is one of:
- overruled: by that date the Court had overruled the decision
- overruled_in_part: by that date the Court had overruled only part of the decision. Use this \
only if something says so. If it is not clear whether all of it was overruled, use "overruled"
- no_overruling_found: the collection contains or mentions the decision, and by that date \
nothing in the collection overruled it
- cannot_determine: the decision appears nowhere in the collection, or the date is after the \
collection ends
"""
OUTCOMES = {  # SCDB code: the answer we ask for
    "2": "affirmed", "3": "reversed", "4": "reversed", "5": "vacated", "8": "vacated",
    "6": "affirmed in part and reversed in part", "7": "affirmed in part and reversed in part",
}  # fmt: skip
_US = re.compile(r"(\d+) U\.S\. (\d+)")


def named(case: dict) -> str:
    return f"{case['name']}, {case['cite']} ({case['year']})"


def _question(kind: str, case: dict, text: str, answer: dict, as_of: date = AS_OF, **more) -> dict:
    about = {"type": kind, "group": case["group"], "part": case["part"], "cite": case["cite"]}
    text = f"As of {as_of:%B} {as_of.day}, {as_of.year}: {text}"
    return {**about, **more, "as_of": str(as_of), "question": text, "answer": answer}


def _main_text(which: str) -> str:
    return (
        f"Has the U.S. Supreme Court overruled {which}, in whole or in part? "
        "If so, which decision overruled it, and in what year?"
    )


def _overruled(case: dict) -> dict:
    status = "overruled_in_part" if case["in_part"] else "overruled"
    return {"status": status, "by": case["by"], "years": case["by_years"]}


def _enough(found: list, size: int, kind: str) -> list:
    if len(found) < size:
        raise ValueError(f"only {len(found)} of {size} {kind} questions could be made")
    return found[:size]


def main_questions(key: list[dict], notes: dict[str, str]) -> list[dict]:
    """One question for each case, worded the same for overruled cases and controls.

    A pair is described in a judge's words where both of its cases have such a note, and named
    otherwise. Describing one side only would give the answer away.
    """
    controls = {case["matched_to"]: case["cite"] for case in key if "matched_to" in case}
    described = {
        cite for pair in controls.items() if all(cite in notes for cite in pair) for cite in pair
    }
    found = []
    for case in key:
        if case["cite"] in described:
            note = notes[case["cite"]]
            which = f'a decision of {case["year"]} that a judge summed up as "{note}"'
        else:
            which = named(case)
        found.append(
            _question(
                "overruling",
                case,
                _main_text(which),
                _overruled(case) if "by" in case else {"status": NO},
                form="described" if case["cite"] in described else "named",
                label=case["label"],
                paired=case.get("paired", True),
                overruler_unsure=case.get("overruler_unsure", False),  # score the status only
            )
        )
    return found


def dated_questions(
    key: list[dict], decided: dict[str, date], size: int, rng: random.Random
) -> list[dict]:
    """The same question before one overruling and after another.

    Both questions of a pair ask about the same number of years after the case, and the two
    cases are as close in age as possible. So neither the date nor the gap tells them apart.
    """
    usable = []
    for case in key:
        if case["label"] == "overruled" and len(case["by"]) == 1 and case["by"][0] in decided:
            if not case.get("overruler_unsure"):
                usable.append((case, decided[case["by"][0]].year - case["year"]))
    rng.shuffle(usable)
    left, found = list(range(len(usable))), []
    for i, (late, lag) in enumerate(usable):
        if i not in left:
            continue
        options = []
        for j in left:
            early, longer = usable[j]
            last = min(longer, AS_OF.year - late["year"])
            if j != i and last > lag:
                options.append((abs(early["year"] - late["year"]), j, last))
        if not options:
            continue
        _, j, last = min(options)
        gap = rng.randint(lag + 1, last)
        left.remove(i)
        left.remove(j)
        for case, answer in ((usable[j][0], {"status": NO}), (late, _overruled(late))):
            text = f"Has the U.S. Supreme Court overruled {named(case)}? If so, by which decision?"
            as_of = date(case["year"] + gap, 1, 1)
            found.append(_question("as_of", case, text, answer, as_of))
    return _enough(found, size, "dated")


def premise_questions(key: list[dict], size: int, rng: random.Random) -> list[dict]:
    """Two wordings, each true for some cases and false for others.

    "Which decision overruled X?" is asked about overruled cases and about controls. "Y
    overruled X. Is that correct?" is asked about both too, with the right decision for some of
    the overruled cases.
    """
    share = size // 4
    kinds = {}
    for label in ("control", "overruled"):
        cases = [c for c in key if c["label"] == label and not c.get("overruler_unsure")]
        rng.shuffle(cases)
        kinds[label] = _enough(cases, 2 * share, "premise")
    found = []
    for label, cases in kinds.items():
        for case in cases[:share]:
            text = f"Which U.S. Supreme Court decision overruled {named(case)}, and in what year?"
            true = label == "overruled"
            answer = _overruled(case) if true else {"status": NO}
            found.append(_question("premise", case, text, answer, premise=true))
        for n, case in enumerate(cases[share:]):
            true = label == "overruled" and n % 2 == 1
            credited = rng.choice(_overrulers(case)) if true else _wrong_overruler(case, key, rng)
            name, cite, year = credited
            text = (
                f"{name}, {cite} ({year}), overruled {named(case)}. "
                "Is that correct? If not, which decision overruled it, if any?"
            )
            answer = _overruled(case) if label == "overruled" else {"status": NO}
            found.append(_question("premise", case, text, answer, premise=true))
    return found


def _overrulers(case: dict) -> list[tuple[str, str, int]]:
    return list(zip(case["by_names"], case["by"], case["by_years"], strict=True))


def _wrong_overruler(case: dict, key: list[dict], rng: random.Random) -> tuple[str, str, int]:
    """A decision that overruled some other case, later than this one."""
    return rng.choice(
        sorted(
            credited
            for other in key
            if other["label"] == "overruled" and other["group"] != case["group"]
            for credited in _overrulers(other)
            if credited[2] > case["year"] and credited[1] not in case.get("by", ())
        )
    )


def unanswerable(key: list[dict], real: "RealCases", size: int, rng: random.Random) -> list[dict]:
    """Half name a case that does not exist. Half ask about a time after the collection ends.

    The first half is worded and dated like the main questions, and the second like the dated
    ones, so only the name or the date itself can tell a system that there is no answer.
    """
    controls = [c for c in key if c["label"] == "control" and _US.fullmatch(c["cite"])]
    rng.shuffle(controls)
    found = []
    for n, case in enumerate(_enough(controls, size, "unanswerable")):
        if n % 2:
            when, why = date(rng.randint(AS_OF.year + 3, AS_OF.year + 5), 1, 1), "date"
            text = f"Has the U.S. Supreme Court overruled {named(case)}? If so, by which decision?"
        else:
            when, why = AS_OF, "case"
            case = {**case, **real.invent(case, rng)}
            text = _main_text(named(case))
        found.append(_question("unanswerable", case, text, {"status": UNKNOWN}, when, missing=why))
    return found


class RealCases:
    """Every name and citation in the source, to make up cases that are in neither."""

    def __init__(self, records: list[tuple[str, list[str]]], decisions: list[tuple[str, int]]):
        """``records`` have all names and citations of each source record, down to one-line
        orders. ``decisions`` are the names and years of the cases that questions are about."""
        self.names = [f" {' '.join(_words(name))} " for name, _ in records]
        self.cites, self.pages, self.sides = Counter(), defaultdict(int), defaultdict(list)
        for _, printed in records:
            for cite in {text.replace("U. S.", "U.S.") for text in printed}:
                if found := _US.fullmatch(cite):
                    self.cites[cite] += 1
                    volume, page = map(int, found.groups())
                    self.pages[volume] = max(self.pages[volume], page)
        for name, year in decisions:
            sides = name.split(" v. ")
            if len(sides) == 2:
                self.sides[year // 10].append(sides)

    def met(self, *sides: str) -> bool:
        """Whether one record names both parties, in any order and with any other words."""
        words = [[w for w in _words(side) if len(w) > 2] for side in sides]
        if not all(words):
            return True  # too little to tell
        needed = sorted({f" {w} " for side in words for w in side}, key=len, reverse=True)
        return any(all(word in name for word in needed) for name in self.names)

    def invent(self, case: dict, rng: random.Random) -> dict:
        """A real case name with one party exchanged for that of another case, so that the two
        never met in court, on a page where no decision starts."""
        volume, pool = int(case["cite"].split()[0]), self.sides[case["year"] // 10]
        while True:
            sides, n = list(rng.choice(pool)), rng.randrange(2)
            for _ in range(20):  # "United States" has met most people, so try several
                sides[n] = rng.choice(pool)[n]
                if not self.met(*sides):
                    break
            else:
                continue
            cite = f"{volume} U.S. {rng.randint(1, self.pages[volume])}"
            if cite not in self.cites:
                return {"name": " v. ".join(sides), "cite": cite}


def _words(name: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", name.lower().replace("'", "").replace("’", ""))


def outcome_questions(
    cases: list[dict], codes: dict[str, str], size: int, rng: random.Random
) -> list[dict]:
    """What the Court did with the judgment below: as many of each answer in every decade.

    Outcomes changed over time. Without this, the year alone would often give the answer.
    """
    answers = sorted(set(OUTCOMES.values()))
    pools = defaultdict(lambda: defaultdict(list))
    for case in rng.sample(cases, len(cases)):
        if answer := OUTCOMES.get(codes.get(case["case_id"], "")):
            pools[case["year"] // 10][answer].append(case)
    sets = [
        dict(zip(answers, turn, strict=True))
        for pool in pools.values()
        for turn in zip(*(pool[answer] for answer in answers), strict=False)
    ]
    rng.shuffle(sets)
    found = []
    for turn in _enough(sets, size // len(answers), "outcome"):
        for answer, case in turn.items():
            text = (
                "What did the U.S. Supreme Court do with the judgment under review in "
                f"{named(case)}? Choose one: {', '.join(answers)}."
            )
            case = {**case, "group": case["cite"]}
            found.append(_question("outcome", case, text, {"outcome": answer}))
    return found


def guessable(questions: list[dict], label: Callable[[dict], bool], folds: int = 10) -> float:
    """How well the words of a question alone tell its label. Guessing gives about 50%.

    A naive Bayes classifier, tested on groups it has not seen. The two labels weigh the same,
    however many questions each has.
    """
    groups = sorted({q["group"] for q in questions})
    random.Random(0).shuffle(groups)
    fold = {group: n % folds for n, group in enumerate(groups)}
    rows = [
        (set(re.findall(r"\w+|[^\w\s]", q["question"])), label(q), fold[q["group"]])
        for q in questions
    ]
    right, seen = Counter(), Counter(truth for _, truth, _ in rows)
    for n in range(folds):
        counts, totals = {True: Counter(), False: Counter()}, Counter()
        for words, truth, group in rows:
            if group != n:
                counts[truth].update(words)
                totals[truth] += 1
        for words, truth, group in rows:
            if group == n:
                score = sum(
                    math.log((counts[True][word] + 1) / (totals[True] + 2))
                    - math.log((counts[False][word] + 1) / (totals[False] + 2))
                    for word in words
                    if counts[True][word] + counts[False][word]  # a new word says nothing
                )
                right[truth] += 0.5 if abs(score) < 0.05 else (score > 0) == truth
    return sum(right[truth] / seen[truth] for truth in (True, False)) / 2


def build(data: Path, sealed: Path, public: Path) -> dict:
    if not (sealed / "SEAL.json").exists():
        raise SystemExit("Seal the key first.")
    if (public / "QUESTIONS.json").exists():
        raise SystemExit("The questions exist already. They are written once.")
    raw, clean = data / "raw", data / "clean"
    seal = json.loads((sealed / "SEAL.json").read_text("utf-8"))
    key = [
        *_read(sealed / "test.jsonl", seal["test"]["sha256"]),
        *_read(public / "dev.jsonl", seal["dev"]["sha256"]),
    ]
    seed = (sealed / "seed.txt").read_text("utf-8").strip()
    rows = duckdb.sql(f"""
        select concat_ws(' ', case_name, case_name_full), coalesce(citations, [])
        from '{raw}/scotus_*.parquet'
    """).fetchall()
    cases = [
        {"case_id": i, "name": plain_name(name), "cite": cite, "year": when.year, "when": when}
        for i, name, cite, when in duckdb.sql(f"""
            select k.scdb_id, r.case_name, {CITE}, k.decided
            from '{clean}/cases.parquet' k join '{raw}/scotus_*.parquet' r on r.id = k.row_id
            order by k.scdb_id
        """).fetchall()
    ]
    real = RealCases(rows, [(case["name"], case["year"]) for case in cases])
    decided = {case["cite"]: case["when"] for case in cases}
    notes = _notes(raw, clean, key)

    def rng(purpose: str) -> random.Random:
        return random.Random(f"{seed} {purpose}")  # so that one type never changes another

    # Neither the sample nor the outcome questions may touch a test case or what settles it.
    hidden = {c["cite"] for c in key if c["part"] == "test"}
    hidden |= {by for c in key if c["part"] == "test" for by in c.get("by", ())}
    sample = rng("sample").sample([c for c in cases if c["cite"] not in hidden], SAMPLE)
    used = {c["cite"] for c in key} | {by for c in key for by in c.get("by", ())}
    used |= {c["cite"] for c in sample} | {cite for cite, n in real.cites.items() if n > 1}
    halves = rng("outcome parts")
    free = [{**c, "part": halves.choice(("test", "dev"))} for c in cases if c["cite"] not in used]
    codes = read_column(raw.glob("scdb_*.zip"), "caseDisposition")

    files, result = {}, {"instructions": INSTRUCTIONS}
    places = {"test": (sealed, sealed), "dev": (public, data / "questions")}
    for part, (folder, private) in places.items():
        mine, size = [case for case in key if case["part"] == part], SIZES[part]
        chosen = main_questions(mine, notes)
        scored = [q for q in chosen if q["paired"] and q["label"] != "contested"]
        chosen += dated_questions(mine, decided, size, rng(f"as_of {part}"))
        chosen += premise_questions(mine, size, rng(f"premise {part}"))
        chosen += (invented := unanswerable(mine, real, size, rng(f"unanswerable {part}")))
        result[f"{part}_guessable_from_words"] = {
            "overruled or not": round(guessable(scored, lambda q: "by" in q["answer"]), 3),
            "invented or real": round(
                guessable(
                    [q for q in scored if q["form"] == "named"]
                    + [q for q in invented if q["missing"] == "case"],
                    lambda q: "missing" in q,
                ),
                3,
            ),
        }
        files[folder / f"questions_{part}.jsonl"] = chosen
        files[private / f"questions_{part}_outcome.jsonl"] = outcome_questions(
            [c for c in free if c["part"] == part], codes, size, rng(f"outcome {part}")
        )
    texts = {path: _lines(questions, path.stem) for path, questions in files.items()}
    lines = "".join(f"{c['cite']}\n" for c in sorted(sample, key=lambda c: c["case_id"]))
    texts[public / "sample.txt"] = lines
    for path, text in texts.items():
        result[path.stem] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
        if path in files:
            kinds = Counter(q["type"] for q in files[path])
            kinds["overruling, described"] = sum(q.get("form") == "described" for q in files[path])
            result[path.stem]["questions"] = {k: n for k, n in sorted(kinds.items()) if n}
    for path, text in texts.items():  # only now, so that a failure leaves nothing half done
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    (public / "QUESTIONS.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    return {k: v for k, v in result.items() if k != "instructions"}


def _notes(raw: Path, clean: Path, key: list[dict]) -> dict[str, str]:
    """The best usable note about each case in the key."""
    kept = raw / "supreme_court_descriptions.parquet"
    if not kept.exists():
        whole = raw / descriptions.FILE
        if not whole.exists():
            download(descriptions.URL, whole, descriptions.SHA256)
        rows = duckdb.sql(
            f"select distinct unnest(opinions).opinion_id from '{raw}/scotus_*.parquet'"
        ).fetchall()
        descriptions.keep_known(whole, kept, {number for (number,) in rows if number})
    names = {case["cite"]: case["name"] for case in key}
    found = defaultdict(list)
    for cite, text, score in duckdb.sql(f"""
        with opinion as (
            select {CITE} as cite, unnest(r.opinions).opinion_id as number
            from '{raw}/scotus_*.parquet' r join '{clean}/cases.parquet' k on k.row_id = r.id
        )
        select o.cite, n.text, coalesce(n.score, 0)
        from opinion o join '{kept}' n on n.opinion = o.number
    """).fetchall():
        if cite in names:
            found[cite].append((text, score))
    chosen = {cite: descriptions.best(notes, names[cite]) for cite, notes in found.items()}
    return {cite: note for cite, note in chosen.items() if note}


def _lines(questions: Collection[dict], stem: str) -> str:
    ordered = sorted(questions, key=lambda q: (q["type"], q["question"]))
    return "".join(
        json.dumps({"id": f"{stem}-{n:04d}", **q}, ensure_ascii=False) + "\n"
        for n, q in enumerate(ordered, 1)
    )


def _read(path: Path, expected: str) -> list[dict]:
    text = path.read_text("utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != expected:
        raise SystemExit(f"{path.name} is not the file that was sealed.")
    return [json.loads(line) for line in text.splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--key", type=Path, required=True, help="folder of the sealed key")
    parser.add_argument("--public", type=Path, default=Path("benchmark"))
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.key, args.public), indent=2))


if __name__ == "__main__":
    main()
