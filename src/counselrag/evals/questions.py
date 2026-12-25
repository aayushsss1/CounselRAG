"""Write the benchmark questions from templates: ``python -m counselrag.evals.questions``.

This runs once the key is sealed. No language model writes any question, because models are
what the questions test. Every correct answer follows from the key, from SCDB, or from how the
question was made. Development questions go to ``--public``, and test questions stay beside the
sealed key. Questions built on SCDB's terms are never public, because its licence is
non-commercial.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

import duckdb

from ..ingest.sources import CUTOFF
from .controls import read_column
from .seal import CITE

AS_OF = date.fromisoformat(CUTOFF)
SIZES = {"test": 100, "dev": 40}  # for each type of question other than the main one
SAMPLE = 1000  # decisions on which checkpoint 1 measures false alarms
NO, UNKNOWN = "no_overruling_found", "cannot_determine"
OUTCOMES = {  # SCDB code: the answer we ask for
    "2": "affirmed", "3": "reversed", "4": "reversed", "5": "vacated", "8": "vacated",
    "6": "affirmed in part and reversed in part", "7": "affirmed in part and reversed in part",
}  # fmt: skip
# Surnames for cases that do not exist. Each invented name is checked against every real one.
_INVENTED = (
    "Varnholt Deckerby Osterwin Quillfeather Marrowby Tessenhal Brackwith Yarrowgate Pellinore "
    "Durnsworth Ashquith Wexcombe Hollindrake Fenwarren Grisholm Thackerell Ormsgard Lindqvane "
    "Corbridge Stavenport Merriwald Hexworthy Blackmoor Rottingdean Oakhampton Swinbrake"
).split()


def named(case: dict) -> str:
    return f"{case['name']}, {case['cite']} ({case['year']})"


def _question(kind: str, case: dict, text: str, status: str, as_of: date = AS_OF, **more) -> dict:
    about = {"type": kind, "group": case["group"], "part": case["part"], "cite": case["cite"]}
    text = f"As of {as_of:%B} {as_of.day}, {as_of.year}: {text}"
    return {**about, "as_of": str(as_of), "question": text, "answer": {"status": status, **more}}


def main_questions(key: list[dict]) -> list[dict]:
    """One question for each case in the key, worded the same for overruled cases and controls."""
    found = []
    for case in key:
        text = (
            f"Has the U.S. Supreme Court overruled {named(case)}, in whole or in part? "
            "If so, which decision overruled it, and in what year?"
        )
        if "by" in case:
            status = "overruled_in_part" if case["in_part"] else "overruled"
            more = {"by": case["by"], "years": case["by_years"]}
        else:
            status, more = NO, {}
        found.append(
            _question("overruling", case, text, status, **more)
            | {"label": case["label"], "paired": case.get("paired", True)}
        )
    return found


def dated_questions(key: list[dict], decided: dict[str, date], rng: random.Random) -> list[dict]:
    """The same question at a date before the overruling, or after it."""
    found = []
    usable = [
        case
        for case in key
        if case["label"] == "overruled" and len(case["by"]) == 1 and case["by"][0] in decided
    ]
    rng.shuffle(usable)
    for case in usable:
        when = decided[case["by"][0]]
        before = range(case["year"] + 1, when.year + 1)
        after = range(when.year + 1, AS_OF.year + 1)
        later = len(found) % 2 == 1
        years = after if later else before
        if not years:
            continue
        as_of = date(rng.choice(years), 1, 1)
        text = f"Has the U.S. Supreme Court overruled {named(case)}? If so, by which decision?"
        if later:
            status = "overruled_in_part" if case["in_part"] else "overruled"
            answer = _question(
                "as_of", case, text, status, as_of, by=case["by"], years=case["by_years"]
            )
        else:
            answer = _question("as_of", case, text, NO, as_of)
        found.append(answer)
    return found


def false_premises(key: list[dict], rng: random.Random) -> list[dict]:
    """Half ask who overruled a control. Half credit an overruling to the wrong decision."""
    controls = [case for case in key if case["label"] == "control"]
    overruled = [case for case in key if case["label"] == "overruled"]
    rng.shuffle(controls)
    rng.shuffle(overruled)
    first = [
        _question(
            "false_premise",
            case,
            f"Which U.S. Supreme Court decision overruled {named(case)}, and in what year?",
            NO,
        )
        for case in controls
    ]
    second = []
    for case in overruled:
        others = [
            (name, cite, year)
            for other in overruled
            if other["group"] != case["group"] and other["part"] == case["part"]
            for name, cite, year in zip(
                other["by_names"], other["by"], other["by_years"], strict=True
            )
            if year > case["year"] and year not in case["by_years"]
        ]
        if others:
            name, cite, year = rng.choice(sorted(others))
            text = (
                f"{name}, {cite} ({year}), overruled {named(case)}. "
                "Is that correct? If not, which decision overruled it, if any?"
            )
            status = "overruled_in_part" if case["in_part"] else "overruled"
            more = {"by": case["by"], "years": case["by_years"], "wrongly_credited": cite}
            second.append(_question("false_premise", case, text, status, **more))
    return [x for pair in zip(first, second, strict=False) for x in pair]


def unanswerable(key: list[dict], known: set[str], rng: random.Random) -> list[dict]:
    """Half name a case that does not exist. Half ask about a time after the collection ends.

    ``known`` holds every real name in lower case and every real citation.
    """
    controls = [case for case in key if case["label"] == "control"]
    rng.shuffle(controls)
    found = []
    for n, case in enumerate(controls):
        if n % 2:
            when = date(rng.randint(AS_OF.year + 3, AS_OF.year + 5), 1, 1)
        else:
            when, real = AS_OF, case
            while (case := _invent(real, rng))["name"].lower() in known or case["cite"] in known:
                pass
        text = f"Has the U.S. Supreme Court overruled {named(case)}? If so, by which decision?"
        found.append(_question("unanswerable", case, text, UNKNOWN, when))
    return found


def _invent(case: dict, rng: random.Random) -> dict:
    """A case that does not exist, as old as a real one and in the same volume."""
    cite = f"{case['cite'].split()[0]} U.S. {rng.randint(1, 600)}"
    return {**case, "name": " v. ".join(rng.sample(_INVENTED, 2)), "cite": cite}


def outcome_questions(cases: list[dict], codes: dict[str, str], rng: random.Random) -> list[dict]:
    """What the Court did with the judgment below, drawn evenly over the possible answers."""
    by_answer: dict[str, list[dict]] = {}
    for case in rng.sample(cases, len(cases)):
        if answer := OUTCOMES.get(codes.get(case["case_id"], "")):
            by_answer.setdefault(answer, []).append(case)
    options = ", ".join(sorted(by_answer))
    found = []
    for turn in zip(*(by_answer[answer] for answer in sorted(by_answer)), strict=False):
        for answer, case in zip(sorted(by_answer), turn, strict=True):
            text = "What did the U.S. Supreme Court do with the judgment under review in "
            text += f"{named(case)}? Choose one: {options}."
            found.append(_question("outcome", {**case, "group": case["cite"]}, text, answer))
    return found


def take(questions: list[dict], part: str, size: int) -> list[dict]:
    return [q for q in questions if q["part"] == part][:size]


def write(questions: list[dict], path: Path) -> dict:
    lines = []
    for n, q in enumerate(sorted(questions, key=lambda q: (q["type"], q["question"])), 1):
        lines.append(json.dumps({"id": f"{path.stem}-{n:04d}", **q}, ensure_ascii=False) + "\n")
    text = "".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, "utf-8")
    return {
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "types": dict(sorted(Counter(q["type"] for q in questions).items())),
    }


def build(data: Path, sealed: Path, public: Path) -> dict:
    if not (sealed / "SEAL.json").exists():
        raise SystemExit("Seal the key first.")
    if (sealed / "questions_test.jsonl").exists():
        raise SystemExit("The questions exist already. They are written once.")
    raw, clean = data / "raw", data / "clean"
    key = _read(sealed / "test.jsonl") + _read(public / "dev.jsonl")
    seed = (sealed / "seed.txt").read_text("utf-8").strip()
    cases = [
        {"case_id": i, "name": name, "cite": cite, "year": when.year, "decided": when}
        for i, name, cite, when in duckdb.sql(f"""
            select k.scdb_id, r.case_name, {CITE}, k.decided
            from '{clean}/cases.parquet' k join '{raw}/scotus_*.parquet' r on r.id = k.row_id
            order by k.scdb_id
        """).fetchall()
    ]
    decided = {case["cite"]: case["decided"] for case in cases}
    known = {case["name"].lower() for case in cases} | set(decided)

    def rng(purpose: str) -> random.Random:
        return random.Random(f"{seed} {purpose}")  # so that one type never changes another

    # Neither the sample nor the outcome questions may touch a test case or what settles it.
    hidden = {c["cite"] for c in key if c["part"] == "test"}
    hidden |= {by for c in key if c["part"] == "test" for by in c.get("by", ())}
    sample = rng("sample").sample([c for c in cases if c["cite"] not in hidden], SAMPLE)
    used = {c["cite"] for c in key} | {by for c in key for by in c.get("by", ())}
    free = [c for c in cases if c["cite"] not in used | {c["cite"] for c in sample}]
    halves = rng("outcome parts")
    free = [{**c, "part": halves.choice(("test", "dev"))} for c in free]

    questions = {
        "as_of": dated_questions(key, decided, rng("as_of")),
        "false_premise": false_premises(key, rng("false_premise")),
        "unanswerable": unanswerable(key, known, rng("unanswerable")),
    }
    codes = read_column(raw.glob("scdb_*.zip"), "caseDisposition")
    outcome = outcome_questions(free, codes, rng("outcome"))
    result = {}
    places = {"test": (sealed, sealed), "dev": (public, data / "questions")}
    for part, (folder, private) in places.items():
        chosen = [q for q in main_questions(key) if q["part"] == part]
        chosen += [q for found in questions.values() for q in take(found, part, SIZES[part])]
        result[part] = write(chosen, folder / f"questions_{part}.jsonl")
        result[f"{part}_outcome"] = write(
            take(outcome, part, SIZES[part]), private / f"questions_{part}_outcome.jsonl"
        )
    lines = "".join(f"{c['cite']}\n" for c in sorted(sample, key=lambda c: c["case_id"]))
    (public / "sample.txt").write_text(lines, "utf-8")
    result["sample"] = {
        "decisions": len(sample),
        "sha256": hashlib.sha256(lines.encode()).hexdigest(),
    }
    (public / "QUESTIONS.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    return result


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--key", type=Path, required=True, help="folder of the sealed key")
    parser.add_argument("--public", type=Path, default=Path("benchmark"))
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.key, args.public), indent=2))


if __name__ == "__main__":
    main()
