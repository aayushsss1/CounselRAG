"""Build the answer key in a folder outside the repository: ``python -m counselrag.evals.build``.

1. ``draft`` writes the entries, the controls and the packets to read.
2. ``compare`` checks what two readers wrote and lists the items that need a closer look.
3. ``deeper`` gathers more passages for those.
4. ``settle`` turns the readings into labels and drops doubtful controls.
5. ``replace`` finds new controls for dropped ones and poor matches, to be read as before.
6. ``balance`` checks that metadata does not give the labels away.
7. ``widen`` shows more of the overruling decision for items that are still open. ``again``
   gives an open item to the first two readers once more, if the search now finds more.
8. ``review`` makes the page on which the owner decides what is left.
9. ``others`` lists decisions that may have overruled a case although the table does not say
   so, and ``correct`` adds those that two more readers confirm.
10. ``seal`` applies the owner's answers, fixes the split and publishes a fingerprint.

Every step prints totals only, because whoever runs it may also work on the extractor being
tested.
"""

import argparse
import hashlib
import json
import random
import re
import secrets
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path
from string import ascii_uppercase

import duckdb

from ..ingest import official_table as table
from ..ingest.fetch import download
from ..ingest.sources import CUTOFF
from ..ingest.text import decode
from . import (
    answers,
    balance,
    citations,
    cites,
    controls,
    key,
    language,
    overrulers,
    reading,
    review,
    seal,
)

LINKS = "supreme_court_citations.parquet"
DEV_GROUPS = 60
PACKET = 40  # items in one packet
SPOT_CHECKS = 50
EXCLUDED = "excluded_controls.jsonl"
SEEN = "seen.txt"  # citations that someone working on the extractor has already seen
PASSAGES = 4  # shown for each item in the first reading
REPEATS = 0.15  # settled items hidden among new ones, so that a packet is not all controls
WIDER = 1800  # extra characters on each side
DEEPER, DEEPER_PACKET = 10, 20  # passages for each doubtful item, and items in those packets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--key", type=Path, required=True, help="folder outside the repository")
    parser.add_argument("--seen-cites", type=Path, nargs="*", default=[])
    parser.add_argument("--seen-text", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--drop-doubtful",
        action="store_true",
        help="drop controls that two readings did not settle, without a third reading",
    )
    parser.add_argument("--owner", type=Path, help="answers saved from the review page")
    parser.add_argument("--public", type=Path, default=Path("benchmark"))
    args = parser.parse_args()
    if (args.key / "SEAL.json").exists():
        raise SystemExit("This key is sealed. It cannot be changed.")
    print(json.dumps(STEPS[args.step](args), indent=2))


def _draft(args) -> dict:
    if (args.key / "answers").exists():
        raise SystemExit("These packets have been read. A new draft would not match the answers.")
    return draft(args.data, args.key, args.seen_cites, args.seen_text)


STEPS = {
    "draft": _draft,
    "compare": lambda args: compare(args.key),
    "deeper": lambda args: deeper(args.data, args.key),
    "settle": lambda args: settle(args.key, args.drop_doubtful),
    "replace": lambda args: replace_controls(args.data, args.key),
    "balance": lambda args: check_balance(args.data, args.key),
    "widen": lambda args: widen(args.data, args.key),
    "again": lambda args: read_again(args.data, args.key),
    "review": lambda args: make_review(args.key),
    "others": lambda args: other_overrulers(args.data, args.key),
    "correct": lambda args: correct(args.key),
    "seal": lambda args: seal_key(args),
}


def fetch(raw: Path) -> None:
    pdf = raw / "overruled_table_2022.pdf"
    if not pdf.exists():
        download(table.URL, pdf, table.SHA256)
    if not (raw / LINKS).exists():
        whole = raw / citations.FILE
        if not whole.exists():
            download(citations.URL, whole, citations.SHA256)
        rows = duckdb.sql(
            f"select distinct unnest(opinions).opinion_id from '{raw}/scotus_*.parquet'"
        ).fetchall()
        citations.keep_known(whole, raw / LINKS, {number for (number,) in rows if number})


def load_cases(raw: Path, clean: Path) -> list[key.Case]:
    """Matched decisions, then source rows for citations that SCDB does not cover."""
    cases = [
        key.Case(*row)
        for row in duckdb.sql(f"""
            select scdb_id, name, decided, coalesce(us_cite, ''), coalesce(docket, '')
            from '{clean}/cases.parquet'
        """).fetchall()
    ]
    held = {key.cite_key(case.cite) for case in cases}
    for number, name, decided, printed in duckdb.sql(f"""
        select id, case_name, date_filed, citations from '{raw}/scotus_*.parquet'
        where date_filed is not null and citations is not null order by id
    """).fetchall():
        for cite in printed:
            if re.match(r"\d+ U\. ?S\. \d+$", cite) and key.cite_key(cite) not in held:
                cases.append(key.Case(f"cl:{number}", name or "", decided, cite))
                break
    return cases


def _table(raw: Path, clean: Path) -> tuple[list[table.Row], key.Finder]:
    pages = table.read_pdf((raw / "overruled_table_2022.pdf").read_bytes())
    return table.parse_table(table.find_table(pages)), key.Finder(load_cases(raw, clean))


def _never_controls(rows: list[table.Row], finder: key.Finder) -> set[str]:
    """Every decision the table names on either side, at any date, and a few it lacks.

    A listed case can have a second decision in the same dispute, which fell with it.
    """
    listed = [item for row in rows for item in (row.overruling, *row.overruled)]
    listed += [table.Listed("", cite, 0) for cite in controls.NOT_CONTROLS]
    never = {case.case_id: case for item in listed if (case := finder.find(item))}
    decided = defaultdict(list)
    for case in never.values():
        decided[_parties(case.name)].append(case.decided.year)
    return set(never) | {
        case.case_id
        for case in finder.cases
        if any(abs(case.decided.year - year) <= 5 for year in decided.get(_parties(case.name), ()))
    }


def _parties(name: str) -> frozenset[str]:
    """The names in a case, in any order. Common words count only if there are no others."""
    words = {w.lower() for w in re.findall(r"[^\W\d_]{3,}", name)}
    return frozenset(words - reading.COMMON or words)


def draft(data: Path, folder: Path, seen_cites: list[Path], seen_text: list[Path]) -> dict:
    raw, clean = data / "raw", data / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    fetch(raw)
    seed = _seed(folder)
    rows, finder = _table(raw, clean)
    entries = key.build_entries(rows, finder, date.fromisoformat(CUTOFF))
    seen = key.seen_groups(entries, *_seen(seen_cites, seen_text))
    entries = key.divide(entries, seen, DEV_GROUPS, seed)
    passages = Passages(raw, clean)
    never = _never_controls(rows, finder)
    pairs = _choose_controls(raw, clean, entries, never, seed, passages)
    items = _items(passages, entries, pairs)
    random.Random(seed).shuffle(items)
    for number, item in enumerate(items, 1):
        item["item"] = f"{number:04d}"

    _write(folder / "overruled.jsonl", [asdict(e) for e in entries])
    _write(folder / "controls.jsonl", [asdict(p) for p in pairs])
    _write(folder / "items.jsonl", items)
    packets = _write_packets(folder / "packets", [i for i in items if i["excerpts"]])
    kinds = Counter((i["kind"], "to read" if i["excerpts"] else "no passage") for i in items)
    return {
        **key.summary(entries),
        "groups_seen_before": len(seen),
        "controls": len(pairs),
        "controls_with_overruling_language": sum(p.hard for p in pairs),
        "items": {" ".join(k): n for k, n in sorted(kinds.items())},
        "packets": packets,
    }


def compare(folder: Path) -> dict:
    """Settle the items on which both readers agree with the table, and list the others."""
    every = [i for i in _records(folder / "items.jsonl") if i["excerpts"]]
    items = [i for i in every if "repeat_of" not in i]
    first, second = (answers.read(folder / "answers" / reader) for reader in "AB")
    twice = [
        (reader[i["repeat_of"]], reader[i["item"]])
        for i in every
        for reader in (first, second)
        if i.get("repeat_of") in reader and i["item"] in reader
    ]
    problems, results, look_again = Counter(), Counter(), []
    pairs = []
    for item in items:
        a, b = first.get(item["item"]), second.get(item["item"])
        found = {r: answers.problem(x, item) for r, x in (("A", a), ("B", b))}
        problems.update(f"{reader}: {what}" for reader, what in found.items() if what)
        if a is None or b is None:
            result = "look again"
        else:
            pairs.append((a, b))
            result = answers.verdict(item["kind"], a, b)
            if any(found.values()):
                result = "look again"  # a label must rest on words that are really there
            shown = " ".join(x["text"] for x in item["excerpts"])
            if reading.named_otherwise(shown, item["cite"], item["name"]):
                result = "look again"
                problems["cited under another name"] += 1
        results[f"{item['kind']}: {result}"] += 1
        if result == "look again":
            readings = {r: asdict(x) if x else None for r, x in (("A", a), ("B", b))}
            look_again.append({**item, "readings": readings, "problems": found})
    _write(folder / "look_again.jsonl", look_again)
    return {
        "items": len(items),
        "agreement": answers.agreement(pairs),
        "same answer when read again": answers.agreement(twice),
        "results": dict(sorted(results.items())),
        "problems": dict(sorted(problems.items())),
    }


def widen(data: Path, folder: Path) -> dict:
    """Some decisions name the earlier case only once, far from what they decide about it."""
    status = {r["item"]: r["status"] for r in _records(folder / "status.jsonl")}
    passages = Passages(data / "raw", data / "clean")
    items = []
    for item in _records(folder / "deeper_items.jsonl"):
        if status[item["item"]] != "owner":
            continue
        shown, end = [], ""
        for x in item["excerpts"]:
            if x["later_id"] == item["claimed_by"]:
                if x["text"][:200] in end:
                    continue  # already inside the wider passage before it
                source = next(
                    o.text for o in passages.opinions[x["later_id"]] if x["text"] in o.text
                )
                x = {**x, "text": reading.widen(source, x["text"], WIDER)}
                end += x["text"]
            shown.append(x)
        items.append({**item, "excerpts": shown})
    _write(folder / "wider_items.jsonl", items)
    return {"items": len(items), "packets": _write_packets(folder / "wider", items, 15)}


def read_again(data: Path, folder: Path) -> dict:
    """Replace open items for which the Court's opinion has telling passages nobody has seen.

    The new item has a new number, and settled controls are hidden among the new ones.
    """
    entries = {entry.case_id: entry for entry in _entries(folder)}
    status = {r["item"]: r["status"] for r in _records(folder / "status.jsonl")}
    items, third = _records(folder / "items.jsonl"), _third_items(folder)
    passages = Passages(data / "raw", data / "clean")
    replaced, added = [], []
    for item in items:
        if item["kind"] != "overruled" or status[item["item"]] not in ("owner", "no passage"):
            continue
        entry = entries[item["case_id"]]
        seen = _squeeze(" ".join(x["text"] for x in third.get(item["item"], item)["excerpts"]))
        own = passages.opinions.get(item["claimed_by"], [])
        found = reading.excerpts(own, entry.cite, entry.name, 6, mentions=6)
        if any(
            x.opinion in reading.COURT and x.telling and _squeeze(x.text) not in seen for x in found
        ):
            replaced.append(item["item"])
            added.append({**item, "read_again": True, "excerpts": passages.show(found)})
    rng = random.Random(len(items))
    settled = [i for i in items if i["kind"] == "control" and status[i["item"]] == "settled"]
    for item in rng.sample(settled, min(len(settled), len(added) // 3)):
        added.append({**item, "repeat_of": item["item"]})
    rng.shuffle(added)
    _number(added, items, folder)
    _write(folder / "items.jsonl", [i for i in items if i["item"] not in replaced] + added)
    first = len(list((folder / "packets").glob("packet_*.txt"))) + 1
    packets = _write_packets(folder / "packets", added, first=first) if added else 0
    return {"replaced": len(replaced), "to read": len(added), "packets": packets, "first": first}


def _squeeze(text: str) -> str:
    return "".join(decode(text).split())


def _number(added: list[dict], items: list[dict], folder: Path) -> None:
    """Give each new item a number that no item or answer has ever had."""
    used = {int(i["item"]) for i in items}
    used |= {int(number) for reader in _readings(folder) for number in reader}
    for number, item in enumerate(added, max(used, default=0) + 1):
        item["item"] = f"{number:04d}"


def _readings(folder: Path) -> list[dict[str, answers.Answer]]:
    """Three readings. A reading of the wider passages (D) takes the place of the third."""
    a, b, c, d = (answers.read(folder / "answers" / reader) for reader in "ABCD")
    return [a, b, c | d]


def _third_items(folder: Path) -> dict[str, dict]:
    found = _records(folder / "deeper_items.jsonl") + _records(folder / "wider_items.jsonl")
    return {item["item"]: item for item in found}


def settle(folder: Path, drop_doubtful: bool = False) -> dict:
    """Decide what becomes of every item, and log each control that is dropped."""
    dropped = {r["case_id"]: r for r in _records(folder / EXCLUDED)}
    third_items = _third_items(folder)
    a, b, c = _readings(folder)
    status, totals = [], Counter()
    for item in _records(folder / "items.jsonl"):
        number = item["item"]
        if "repeat_of" in item:
            result = "repeat"
        elif item["kind"] == "control" and item["case_id"] in dropped:
            result = "excluded"
        elif not item["excerpts"]:
            result = "no passage"  # the label would rest on a list alone, and nobody could check
        elif number not in a or number not in b:
            result = "not read yet"
        else:
            shown = " ".join(x["text"] for x in item["excerpts"])
            clear = not (
                answers.problem(a[number], item)
                or answers.problem(b[number], item)
                or reading.named_otherwise(shown, item["cite"], item["name"])
            )
            third = c.get(number)
            if third and answers.problem(third, third_items[number]):
                third = None
            result = answers.settle(item["kind"], a[number], b[number], third, clear)
            if result == "third reading" and item.get("read_again"):
                result = "owner"  # it had its third reading before the search improved
            if drop_doubtful and result == "third reading" and item["kind"] == "control":
                result = "excluded"
            if result == "settled" and item["kind"] == "overruled":
                source = third_items.get(number, item)
                said = [(a[number], item), (b[number], item)]
                said += [(c[number], source)] if number in c else []
                if not answers.well_supported(said):
                    result = "owner"
            if result == "excluded":
                readers = zip("ABC", (a, b, c), strict=True)
                said = {r: x[number].answer for r, x in readers if number in x}
                dropped[item["case_id"]] = {"case_id": item["case_id"], "readings": said}
        status.append({"item": number, "status": result})
        totals[f"{item['kind']}: {result}"] += 1
    _write(folder / EXCLUDED, list(dropped.values()))
    _write(folder / "status.jsonl", status)
    return dict(sorted(totals.items()))


def replace_controls(data: Path, folder: Path) -> dict:
    """Match again where a control was dropped or is a poor match, and list what to read.

    Every control must have been read with the passages the current search finds. Settled
    items are hidden among the new ones, because a packet of controls only would show the
    readers what to expect. Reading them again also shows how steady the readers are.
    """
    raw, clean = data / "raw", data / "clean"
    dropped = {r["case_id"] for r in _records(folder / EXCLUDED)}
    never = _never_controls(*_table(raw, clean)) | dropped
    entries, passages = _entries(folder), Passages(raw, clean)
    earlier = [
        (r["overruled"], r["control"])
        for r in _records(folder / "controls.jsonl")
        if r["control"] not in never
    ]
    pairs = _choose_controls(raw, clean, entries, never, _seed(folder), passages, earlier)
    current = {pair.control for pair in pairs}
    items = _records(folder / "items.jsonl")
    old = {i["case_id"]: i for i in items if i["kind"] == "control" and i["excerpts"]}
    added = []
    for item in _items(passages, [], pairs):
        if not _was_read(item, old.get(item["case_id"])):
            added.append(item)
    unread = {item["case_id"] for item in added}
    for item in _items(passages, entries, []):
        before = [i for i in items if i["case_id"] == item["case_id"] and "claimed_by" in i]
        if item["excerpts"] and not any(
            i["excerpts"] for i in before if i["claimed_by"] == item["claimed_by"]
        ):
            added.append(item)  # the search used to find nothing
            unread.add(item["case_id"])
    kept = [
        i
        for i in items
        if (i["case_id"] in current - unread or i["case_id"] in dropped)
        or (i["kind"] == "overruled" and (i["excerpts"] or i["case_id"] not in unread))
    ]
    rng = random.Random(len(items))
    settled = {r["item"] for r in _records(folder / "status.jsonl") if r["status"] == "settled"}
    again = [i for i in kept if i["item"] in settled and i["kind"] == "overruled"]
    for item in rng.sample(again, min(len(again), round(REPEATS * len(added)))):
        added.append({**item, "repeat_of": item["item"]})
    rng.shuffle(added)
    _number(added, items, folder)
    _write(folder / "controls.jsonl", [asdict(p) for p in pairs])
    _write(folder / "items.jsonl", kept + added)
    first = len(list((folder / "packets").glob("packet_*.txt"))) + 1
    packets = _write_packets(folder / "packets", added, first=first) if added else 0
    return {
        "controls": len(pairs),
        "kept": len(set(earlier) & {(p.overruled, p.control) for p in pairs}),
        "with overruling language": sum(p.hard for p in pairs),
        "to read": dict(Counter("repeat" if "repeat_of" in i else i["kind"] for i in added)),
        "packets": [first + i for i in range(packets)],
    }


def _was_read(item: dict, before: dict | None) -> bool:
    """Whether a reader has already seen every passage here that has overruling language."""
    if before is None:
        return False
    seen = {x["text"] for x in before["excerpts"]}
    about = item["cite"], item["name"]
    return all(
        x["text"] in seen or reading.strength(x["text"], *about) == 2 for x in item["excerpts"]
    )


def check_balance(data: Path, folder: Path) -> dict:
    """How often a simple classifier can tell overruled cases from controls by metadata."""
    raw, clean = data / "raw", data / "clean"
    features, cited = _features(raw, clean), _cited(raw, clean)
    names = dict(duckdb.sql(f"select scdb_id, name from '{clean}/cases.parquet'").fetchall())
    corrections = _records(folder / "corrections.jsonl")
    entries = {e.case_id: e for e in overrulers.add(_entries(folder), corrections)}
    earlier = {}
    for c in corrections:
        when = features[c["by"]].decided
        earlier[c["case_id"]] = min(when, earlier.get(c["case_id"], when))
    end, rows, parts = date.fromisoformat(CUTOFF), [], []
    dropped = {r["case_id"] for r in _records(folder / EXCLUDED)}
    for pair in _records(folder / "controls.jsonl"):
        if pair["control"] in dropped:
            continue
        entry = entries[pair["overruled"]]
        when = date.fromisoformat(pair["as_of"])
        when = min(when, earlier.get(entry.case_id, when))
        for case_id, label in ((entry.case_id, True), (pair["control"], False)):
            x = features[case_id]
            found = balance.features(
                names[case_id], x.decided.year, x.issue_area, x.dissent_votes, x.opinions,
                x.length, cited.count(case_id, when), cited.count(case_id, end),
            )  # fmt: skip
            rows.append((found, label, entry.group))
            parts.append(entry.part)
    test = [row for row, part in zip(rows, parts, strict=True) if part == "test"]
    result = {
        name: sum(balance.accuracy(chosen, seed=seed) for seed in range(3)) / 3
        for name, chosen in (("all", rows), ("test", test))
    }
    return {
        "accuracy": {k: round(v, 3) for k, v in result.items()},
        "limit": balance.LIMIT,
        "passed": max(result.values()) <= balance.LIMIT,
    }


def make_review(folder: Path) -> dict:
    """The page for the owner: everything still open, mixed with settled items to spot-check."""
    status = {r["item"]: r["status"] for r in _records(folder / "status.jsonl")}
    if waiting := sum(s in ("not read yet", "third reading") for s in status.values()):
        raise SystemExit(f"{waiting} items still have to be read.")
    items = {i["item"]: i for i in _records(folder / "items.jsonl") if i["excerpts"]}
    items |= {n: i for n, i in _third_items(folder).items() if n in items}
    readings = _readings(folder)
    for number, item in items.items():
        quotes = [r[number].quote for r in readings if number in r and r[number].quote]
        item["evidence"] = [
            n
            for n, x in enumerate(item["excerpts"])
            if any(answers.has(x["text"], q) for q in quotes)
        ]
    still_open = [i for n, i in items.items() if status[n] == "owner"]
    settled = [i for n, i in items.items() if status[n] == "settled"]
    chosen = review.pick(still_open, settled, SPOT_CHECKS, _seed(folder))
    text = json.dumps(chosen, sort_keys=True)
    version = hashlib.sha256(text.encode()).hexdigest()[:12]  # answers belong to one page only
    (folder / "review.html").write_text(review.page(chosen, version), "utf-8")
    return {"open": len(still_open), "spot_checks": len(chosen) - len(still_open)}


def other_overrulers(data: Path, folder: Path) -> dict:
    """Candidates that the table does not name, each with what that decision itself says."""
    passages = Passages(data / "raw", data / "clean")
    by_cite = {cite: case_id for case_id, cite in passages.cites.items() if cite}
    first, second, _ = _readings(folder)
    items, unread, sources = [], [], Counter()
    asked = defaultdict(list)
    for item in _records(folder / "items.jsonl"):
        if item["kind"] == "overruled" and "repeat_of" not in item:
            asked[item["case_id"]].append(item["item"])
    for entry in _entries(folder):
        after = passages.decided.get(entry.case_id, date(entry.year, 12, 31))
        later = passages.later(entry.cite, entry.name, after)
        alone = set()
        found = {
            by_cite[cite]: "credited by a later opinion"
            for cite in overrulers.credited(later, entry.cite)
            if cite in by_cite
        }
        for number in asked[entry.case_id]:
            said = [r[number].by for r in (first, second) if number in r and r[number].by]
            other = [x for x in said if not any(overrulers.same_case(x, y) for y in entry.by_names)]
            for case_id in {o.case_id for o in later}:
                name = passages.names[case_id]
                if len(said) == 2 and all(overrulers.same_case(x, name) for x in said):
                    found.setdefault(case_id, "named by both readers")
                elif any(overrulers.same_case(x, name) for x in other):
                    alone.add(case_id)
        unread += [
            {"case_id": entry.case_id, "by": case_id, "why": "named by one reader"}
            for case_id in sorted(alone - set(found) - set(entry.by))
            if passages.decided[case_id] > after
        ]
        for case_id, source in sorted(found.items()):
            if case_id in entry.by or passages.decided[case_id] <= after:
                continue
            own = passages.opinions[case_id]
            shown = reading.excerpts(own, entry.cite, entry.name, 6, mentions=3)
            if not shown:  # it never mentions the case, so there is nothing to judge it by
                unread.append({"case_id": entry.case_id, "by": case_id, "why": "no passage"})
            else:
                sources[source] += 1
                about = {"case_id": entry.case_id, "cite": entry.cite, "name": entry.name}
                about |= {"year": entry.year, "by": case_id, "by_name": passages.names[case_id]}
                about |= {"by_year": passages.decided[case_id].year}
                items.append({**about, "excerpts": passages.show(shown)})
    for number, item in enumerate(items, 1):
        item["item"] = f"o{number:03d}"
    _write(folder / "others_items.jsonl", items)
    _write(folder / "others_unread.jsonl", unread)
    _write_packets(folder / "others", items)
    return {
        "candidates": len(items),
        "found because": dict(sources),
        "not judged": dict(Counter(row["why"] for row in unread)),
    }


def correct(folder: Path) -> dict:
    """Keep the candidates that both readers confirm from the Court's own words.

    The rest of what a reader or a later opinion says stays open: such a case is still overruled,
    but it is not used in questions that depend on the date of the overruling.
    """
    readers = [answers.read(folder / "answers" / reader) for reader in ("E", "F")]
    unsure = [row["case_id"] for row in _records(folder / "others_unread.jsonl")]
    kept, totals = [], Counter({"not judged": len(unsure)})
    for item in _records(folder / "others_items.jsonl"):
        found = [reader.get(item["item"]) for reader in readers]
        if any(answers.problem(x, item) for x in found):
            raise SystemExit(f"item {item['item']} has no usable answer yet")
        yes = [x.answer in answers.SAYS_OVERRULED for x in found]
        court = {x["text"] for x in item["excerpts"] if x["opinion"] in reading.COURT}
        if all(yes) and any(answers.has(text, x.quote) for text in court for x in found):
            quote = next(x.quote for x in found if any(answers.has(t, x.quote) for t in court))
            kept.append({
                "case_id": item["case_id"], "by": item["by"], "name": item["by_name"],
                "year": item["by_year"], "quote": quote,
            })  # fmt: skip
            totals["confirmed"] += 1
        elif any(yes):
            unsure.append(item["case_id"])
            totals["unsure"] += 1
        else:
            totals["rejected"] += 1
    _write(folder / "corrections.jsonl", kept)
    _write(folder / "unsure_overrulers.jsonl", [{"case_id": i} for i in sorted(set(unsure))])
    return dict(totals)


def _seen(cites: list[Path], texts: list[Path]) -> tuple[set[str], list[str]]:
    found = {
        f"{volume} U.S. {page}"
        for path in cites
        for volume, page in re.findall(r"(\d+) U\.\s?S\. (\d+)", path.read_text("utf-8"))
    }
    return found, [path.read_text("utf-8") for path in texts]


def seal_key(args) -> dict:
    folder, raw, clean = args.key, args.data / "raw", args.data / "clean"
    if not args.owner:
        raise SystemExit("Give the answers saved from the review page with --owner.")
    if not (folder / SEEN).exists() or not args.seen_text:
        raise SystemExit(f"List what has been seen, in {SEEN} and with --seen-text.")
    owner = review.read_answers(args.owner.read_text("utf-8"))
    items = _records(folder / "items.jsonl")
    status = {r["item"]: r["status"] for r in _records(folder / "status.jsonl")}
    labels, checks = seal.final_labels(items, status, owner)
    about = {
        case_id: {"cite": cite, "name": seal.plain_name(name), "year": when.year}
        for case_id, cite, name, when in duckdb.sql(f"""
            select k.scdb_id, {seal.CITE}, r.case_name, k.decided
            from '{clean}/cases.parquet' k join '{raw}/scotus_*.parquet' r on r.id = k.row_id
        """).fetchall()
    }
    pairs = _records(folder / "controls.jsonl")
    if not (folder / "corrections.jsonl").exists():
        raise SystemExit("Look for overruling decisions that the table lacks first (correct).")
    corrections = _records(folder / "corrections.jsonl")
    entries = seal.divide_again(
        overrulers.add(_entries(folder), corrections),
        [{**about[pair["control"]], "overruled": pair["overruled"]} for pair in pairs],
        *_seen([folder / SEEN, *args.seen_cites], args.seen_text),
    )
    # Nothing starts at such a citation. The table's one case is Justice Powell's separate
    # opinion in Johnson v. Louisiana, and a question about the decision would be unfair.
    entries = [e for e in entries if not e.case_id.startswith("cite:")]
    outside = {e.case_id for e in entries if e.case_id.startswith("cl:")}
    for number, name in (
        duckdb.sql(f"select id, case_name from '{raw}/scotus_*.parquet'").fetchall()
        if outside
        else ()
    ):
        if f"cl:{number}" in outside:
            about[f"cl:{number}"] = {"name": seal.plain_name(name)}
    unsure = {r["case_id"] for r in _records(folder / "unsure_overrulers.jsonl")}
    found = seal.records(entries, pairs, labels, about, corrections, unsure)
    extra = {
        "readers": compare(folder)["agreement"],
        "overruling_decisions_added": len(corrections),
        "owner_spot_checks": dict(checks),
        "excluded": sum(label == "excluded" for label in labels.values()),
    }
    return seal.write(found, folder, args.public, extra)


def _entries(folder: Path) -> list[key.Overruled]:
    return [
        key.Overruled(**{k: tuple(v) if isinstance(v, list) else v for k, v in record.items()})
        for record in _records(folder / "overruled.jsonl")
    ]


def _seed(folder: Path) -> int:
    """Drawn once and kept with the key, so nobody can choose a convenient split."""
    path = folder / "seed.txt"
    if not path.exists():
        path.write_text(f"{secrets.randbits(64)}\n", "utf-8")
    return int(path.read_text("utf-8"))


def _features(raw: Path, clean: Path) -> dict[str, controls.Features]:
    areas = controls.read_column(raw.glob("*.zip"), "issueArea")
    found = duckdb.sql(f"""
        select k.scdb_id, k.decided, k.us_cite, coalesce(k.dissent_votes, 0),
               count(o.opinion_id), coalesce(sum(length(o.text)), 0)
        from '{clean}/cases.parquet' k left join '{clean}/opinions.parquet' o using (scdb_id)
        group by all
    """).fetchall()
    decided = {case_id: when for case_id, when, *_ in found}
    by_cite = {cite: case_id for case_id, _, cite, *_ in found if cite}
    hard = {
        by_cite[passage.cite]
        for case_id, text in duckdb.sql(f"""
            select scdb_id, text from '{clean}/opinions.parquet'
            where regexp_matches(text, '(?i)overrul|overturn|disapprov|repudiat|no longer')
        """).fetchall()
        for passage in language.find(text)
        if passage.cite in by_cite and decided[case_id] > decided[by_cite[passage.cite]]
    }
    return {
        i: controls.Features(i, when, areas.get(i, ""), votes, opinions, length, i in hard)
        for i, when, _, votes, opinions, length in found
    }


def _cited(raw: Path, clean: Path) -> citations.CitedBefore:
    return citations.load(raw, clean / "cases.parquet", raw / LINKS)


def _choose_controls(raw, clean, entries, never, seed, passages, earlier=()) -> list[controls.Pair]:
    features, cited, end = _features(raw, clean), _cited(raw, clean), date.fromisoformat(CUTOFF)
    decided = {case_id: case.decided for case_id, case in features.items()}
    overruled = {
        e.case_id: (features[e.case_id], _first_overruled(e, decided))
        for e in entries
        if e.case_id in features
    }
    part_of = {e.case_id: e.part for e in entries}
    settles = {
        part: {by for e in entries if e.part != part for by in e.by} for part in ("dev", "test")
    }  # the decisions that would give away a case from the other part

    def allowed(case_id: str, control: str) -> bool:
        """Something to read, and nothing that settles a case from the other part.

        Some passage must come from an opinion that cites the control. One that only names
        it may mean another case with the same name.
        """
        shown = passages.control(control, PASSAGES)
        about = passages.cites[control], passages.names[control]
        if reading.named_otherwise(" ".join(x.text for x in shown), *about):
            return False  # it would be dropped after reading
        found = {x.later_case for x in shown}
        citing = passages.citing.get(passages.cites[control], set())
        return bool(found & citing) and not found & settles[part_of[case_id]]

    keep = []
    for case_id, control in earlier:
        case, when = overruled[case_id]
        pair = controls.make_pair(case, features[control], when, end, cited)
        if pair.distance <= controls.KEEP and allowed(case_id, control):
            keep.append(pair)
    pool = [case for case_id, case in features.items() if case_id not in never]
    return controls.choose(overruled, pool, cited, end, seed, keep, allowed)


def _first_overruled(entry: key.Overruled, decided: dict[str, date]) -> date:
    by = zip(entry.by, entry.by_years, strict=True)
    return min(decided.get(case_id, date(year, 12, 31)) for case_id, year in by)


class Passages:
    """Finds what later opinions say about a case."""

    def __init__(self, raw: Path, clean: Path):
        self.names, self.cites, self.decided = {}, {}, {}
        for case_id, name, cite, when in duckdb.sql(f"""
            select k.scdb_id, r.case_name, coalesce(k.us_cite, ''), k.decided
            from '{clean}/cases.parquet' k join '{raw}/scotus_*.parquet' r on r.id = k.row_id
        """).fetchall():
            self.names[case_id], self.cites[case_id], self.decided[case_id] = name, cite, when
        self.opinions = defaultdict(list)
        self.citing = defaultdict(set)  # cases that cite a decision
        self.naming = defaultdict(set)  # cases with a name near overruling language
        self._controls = {}
        for case_id, kind, text in duckdb.sql(
            f"select scdb_id, type, text from '{clean}/opinions.parquet' order by opinion_id"
        ).fetchall():
            self.opinions[case_id].append(reading.Opinion(case_id, kind, text))
            for found in cites.find(text):
                self.citing[found.cite].add(case_id)
            for word in reading.names_near_language(text):
                self.naming[word].add(case_id)

    def later(
        self, cite: str, name: str, after: date, without: tuple = ()
    ) -> list[reading.Opinion]:
        cases = set(self.citing.get(cite, ()))
        if len(names := reading.short_names(name)) == 2:
            cases |= self.naming.get(names[0], set()) & self.naming.get(names[1], set())
        cases = (i for i in cases if self.decided[i] > after and i not in without)
        return [
            o for i in sorted(cases, key=lambda i: (self.decided[i], i)) for o in self.opinions[i]
        ]

    def overruled(self, entry: key.Overruled, by: str, limit: int) -> list[reading.Excerpt]:
        """What the overruling decision says, then other cases, as controls also have."""
        after = self.decided.get(entry.case_id, date(entry.year, 12, 31))
        others = self.later(entry.cite, entry.name, after, without=entry.by)
        extra = reading.excerpts(others, entry.cite, entry.name, limit // 2, mentions=0)
        own = self.opinions.get(by, [])
        found = reading.excerpts(own, entry.cite, entry.name, limit - 1, mentions=3)
        return [*found[: limit - len(extra)], *extra] if found else []

    def control(self, case_id: str, limit: int) -> list[reading.Excerpt]:
        """The latest opinions come first, because they would know of an overruling."""
        if (case_id, limit) in self._controls:
            return self._controls[case_id, limit]
        cite, name = self.cites[case_id], self.names[case_id]
        later = self.later(cite, name, self.decided[case_id])
        later.sort(key=lambda o: self.decided[o.case_id], reverse=True)
        found = reading.excerpts(later, cite, name, limit, mentions=1)
        self._controls[case_id, limit] = found
        return found

    def show(self, found: list[reading.Excerpt]) -> list[dict]:
        return [
            {
                "later_case": self.names[x.later_case],
                "later_id": x.later_case,
                "decided": str(self.decided[x.later_case]),
                "opinion": x.opinion,
                "text": x.text,
            }
            for x in sorted(found, key=lambda x: self.decided[x.later_case])
        ]


def _items(passages, entries, pairs) -> list[dict]:
    """One item for each overruling claimed by the table, and one for each control."""
    items = []
    for e in entries:
        about = {"kind": "overruled", "case_id": e.case_id, "cite": e.cite, "name": e.name}
        for by in e.by:
            shown = passages.show(passages.overruled(e, by, PASSAGES))
            items.append({**about, "year": e.year, "claimed_by": by, "excerpts": shown})
    for pair in pairs:
        about = {"kind": "control", "case_id": pair.control, "cite": passages.cites[pair.control]}
        about |= {"name": passages.names[pair.control], "year": passages.decided[pair.control].year}
        items.append({**about, "excerpts": passages.show(passages.control(pair.control, PASSAGES))})
    return items


def deeper(data: Path, folder: Path) -> dict:
    """Gather more passages for the items that two readings did not settle."""
    entries = {entry.case_id: entry for entry in _entries(folder)}
    passages = Passages(data / "raw", data / "clean")
    items = []
    for item in _records(folder / "look_again.jsonl"):
        if item["kind"] == "overruled":
            found = passages.overruled(entries[item["case_id"]], item["claimed_by"], DEEPER)
        else:
            found = passages.control(item["case_id"], DEEPER)
        about = {k: v for k, v in item.items() if k not in ("readings", "problems")}
        items.append({**about, "excerpts": passages.show(found)})
    _write(folder / "deeper_items.jsonl", items)
    more = sum(len(i["excerpts"]) for i in items)
    return {
        "items": len(items),
        "passages": more,
        "packets": _write_packets(folder / "deeper", items, DEEPER_PACKET),
    }


def _write_packets(folder: Path, items: list[dict], size: int = PACKET, first: int = 1) -> int:
    """Plain text for the readers, without anything that gives the expected answer away."""
    folder.mkdir(exist_ok=True)
    for old in folder.glob("packet_*.txt") if first == 1 else ():
        old.unlink()
    packets = [items[i : i + size] for i in range(0, len(items), size)]
    for number, packet in enumerate(packets, first):
        lines = []
        for item in packet:
            lines.append(f"=== ITEM {item['item']}")
            lines.append(f"EARLIER CASE: {item['name']}, {item['cite']} ({item['year']})")
            for letter, x in zip(ascii_uppercase, item["excerpts"], strict=False):
                lines.append(f"--- {letter}. {x['later_case']} ({x['decided']}), {x['opinion']}")
                lines.append(x["text"])
            lines.append("")
        (folder / f"packet_{number:02d}.txt").write_text("\n".join(lines), "utf-8")
    return len(packets)


def _write(path: Path, records: list[dict]) -> None:
    lines = [json.dumps(record, ensure_ascii=False, default=str) for record in records]
    path.write_text("".join(line + "\n" for line in lines), "utf-8")


def _records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


if __name__ == "__main__":
    main()
