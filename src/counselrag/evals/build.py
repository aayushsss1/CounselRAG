"""Build the answer key in a folder outside the repository: ``python -m counselrag.evals.build``.

``draft`` writes the entries, the controls and the packets to read. ``compare`` checks what
the two readers wrote and lists the items that need a closer look. ``deeper`` gathers more
passages for those. All of them print totals only, because whoever runs them may also work
on the extractor being tested.
"""

import argparse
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

from ..ingest.fetch import download
from ..ingest.sources import CUTOFF
from . import answers, citations, controls, key, language, reading, table

LINKS = "supreme_court_citations.parquet"
DEV_GROUPS = 60
PACKET = 40  # items in one packet
DEEPER, DEEPER_PACKET = 10, 20  # passages for each doubtful item, and items in those packets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["draft", "compare", "deeper"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--key", type=Path, required=True, help="folder outside the repository")
    parser.add_argument("--seen-cites", type=Path, nargs="*", default=[])
    parser.add_argument("--seen-text", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if (args.key / "SEAL.json").exists():
        raise SystemExit("This key is sealed. It cannot be changed.")
    if args.step == "draft":
        if (args.key / "answers").exists():
            raise SystemExit(
                "These packets have been read. A new draft would not match the answers."
            )
        totals = draft(args.data, args.key, args.seen_cites, args.seen_text)
    elif args.step == "compare":
        totals = compare(args.key)
    else:
        totals = deeper(args.data, args.key)
    print(json.dumps(totals, indent=2))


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
    for number, name, decided, cites in duckdb.sql(f"""
        select id, case_name, date_filed, citations from '{raw}/scotus_*.parquet'
        where date_filed is not null and citations is not null order by id
    """).fetchall():
        for cite in cites:
            if re.match(r"\d+ U\. ?S\. \d+$", cite) and key.cite_key(cite) not in held:
                cases.append(key.Case(f"cl:{number}", name or "", decided, cite))
                break
    return cases


def draft(data: Path, folder: Path, seen_cites: list[Path], seen_text: list[Path]) -> dict:
    raw, clean = data / "raw", data / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    fetch(raw)
    seed = _seed(folder)
    cases = load_cases(raw, clean)
    finder = key.Finder(cases)
    rows = table.parse_table(
        table.find_table(table.read_pdf((raw / "overruled_table_2022.pdf").read_bytes()))
    )
    entries = key.build_entries(rows, finder, date.fromisoformat(CUTOFF))
    cites = {
        f"{volume} U.S. {page}"
        for path in seen_cites
        for volume, page in re.findall(r"(\d+) U\.\s?S\. (\d+)", path.read_text("utf-8"))
    }
    texts = [path.read_text("utf-8") for path in seen_text]
    seen = key.seen_groups(entries, cites, texts)
    entries = key.divide(entries, seen, DEV_GROUPS, seed)

    listed = [item for row in rows for item in (row.overruling, *row.overruled)]
    excluded = {case.case_id for item in listed if (case := finder.find(item))}
    excluded |= set(_lines(folder / "excluded_controls.jsonl", "case_id"))
    excluded |= {case.case_id for case in cases if case.cite in controls.NOT_CONTROLS}
    pairs = _choose_controls(raw, clean, entries, excluded, seed)
    items = _items(raw, clean, entries, pairs)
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
    items = [i for i in _records(folder / "items.jsonl") if i["excerpts"]]
    first, second = (answers.read(folder / "answers" / reader) for reader in "AB")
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
        "results": dict(sorted(results.items())),
        "problems": dict(sorted(problems.items())),
    }


def _seed(folder: Path) -> int:
    """Drawn once and kept with the key, so nobody can choose a convenient split."""
    path = folder / "seed.txt"
    if not path.exists():
        path.write_text(f"{secrets.randbits(64)}\n", "utf-8")
    return int(path.read_text("utf-8"))


def _choose_controls(raw, clean, entries, excluded, seed) -> list[controls.Pair]:
    areas = controls.read_issue_areas(raw.glob("*.zip"))
    found = duckdb.sql(f"""
        select scdb_id, decided, coalesce(dissent_votes, 0) > 0, us_cite
        from '{clean}/cases.parquet'
    """).fetchall()
    decided = {case_id: when for case_id, when, _, _ in found}
    by_cite = {cite: case_id for case_id, _, _, cite in found if cite}
    hard = {
        by_cite[passage.cite]
        for case_id, text in duckdb.sql(f"""
            select scdb_id, text from '{clean}/opinions.parquet'
            where regexp_matches(text, '(?i)overrul|overturn|disapprov|repudiat|no longer')
        """).fetchall()
        for passage in language.find(text)
        if passage.cite in by_cite and decided[case_id] > decided[by_cite[passage.cite]]
    }
    features = {
        case_id: controls.Features(case_id, when, areas.get(case_id, ""), dissent, case_id in hard)
        for case_id, when, dissent, _ in found
    }
    overruled = {
        e.case_id: (features[e.case_id], _first_overruled(e, decided))
        for e in entries
        if e.case_id in features
    }
    pool = [case for case_id, case in features.items() if case_id not in excluded]
    cited = citations.load(raw, clean / "cases.parquet", raw / LINKS)
    return controls.choose(overruled, pool, cited, seed)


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
        self.citing = defaultdict(set)
        for case_id, kind, text in duckdb.sql(
            f"select scdb_id, type, text from '{clean}/opinions.parquet' order by opinion_id"
        ).fetchall():
            self.opinions[case_id].append(reading.Opinion(case_id, kind, text))
            for volume, page in set(re.findall(r"\b(\d{1,3}) ?U\. ?S\.,? (\d{1,4})\b", text)):
                self.citing[f"{volume} U.S. {page}"].add(case_id)

    def later(self, cite: str, after: date, without: tuple = ()) -> list[reading.Opinion]:
        cases = (i for i in self.citing[cite] if self.decided[i] > after and i not in without)
        return [
            o for i in sorted(cases, key=lambda i: (self.decided[i], i)) for o in self.opinions[i]
        ]

    def overruled(self, entry: key.Overruled, by: str, limit: int) -> list[reading.Excerpt]:
        """What the overruling decision says, then other cases, as controls also have."""
        after = self.decided.get(entry.case_id, date(entry.year, 12, 31))
        others = self.later(entry.cite, after, without=entry.by)
        extra = reading.excerpts(others, entry.cite, entry.name, limit // 2, mentions=False)
        own = self.opinions.get(by, [])
        found = reading.excerpts(own, entry.cite, entry.name, limit - 1, mentions=True)
        return [*found[: limit - len(extra)], *extra] if found else []

    def control(self, case_id: str, limit: int) -> list[reading.Excerpt]:
        cite = self.cites[case_id]
        later = self.later(cite, self.decided[case_id])
        return reading.excerpts(later, cite, self.names[case_id], limit, mentions=False)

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


def _items(raw, clean, entries, pairs) -> list[dict]:
    """One item for each overruling claimed by the table, and one for each control."""
    passages = Passages(raw, clean)
    items = []
    for e in entries:
        about = {"kind": "overruled", "case_id": e.case_id, "cite": e.cite, "name": e.name}
        for by in e.by:
            shown = passages.show(passages.overruled(e, by, 4))
            items.append({**about, "year": e.year, "claimed_by": by, "excerpts": shown})
    for pair in pairs:
        about = {"kind": "control", "case_id": pair.control, "cite": passages.cites[pair.control]}
        about |= {"name": passages.names[pair.control], "year": passages.decided[pair.control].year}
        items.append({**about, "excerpts": passages.show(passages.control(pair.control, 4))})
    return items


def deeper(data: Path, folder: Path) -> dict:
    """Gather more passages for the items that two readings did not settle."""
    entries = {
        r["case_id"]: key.Overruled(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in r.items()}
        )
        for r in _records(folder / "overruled.jsonl")
    }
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


def _write_packets(folder: Path, items: list[dict], size: int = PACKET) -> int:
    """Plain text for the readers, without anything that gives the expected answer away."""
    folder.mkdir(exist_ok=True)
    for old in folder.glob("packet_*.txt"):
        old.unlink()
    packets = [items[i : i + size] for i in range(0, len(items), size)]
    for number, packet in enumerate(packets, 1):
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
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _lines(path: Path, field: str) -> list[str]:
    return [record[field] for record in _records(path)] if path.exists() else []


if __name__ == "__main__":
    main()
