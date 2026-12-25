"""Turn the raw files into two clean tables: one row per decision, one row per opinion.

    python -m counselrag.ingest --data data

The report printed at the end, and saved beside the tables, is part of the result. It says how
many decisions were found, how sure each match is and how much text has a known author.
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from . import fetch, sources
from .match import Match, Row, match
from .scdb import Decision, read_scdb
from .text import MAJORITY, PLURALITY, TEXT_VERSION, UNSPLIT, choose_opinions, says_i_dissent

COURT_TYPES = {MAJORITY, PLURALITY, UNSPLIT}  # texts that contain the Court's own opinion

OPINION_SCHEMA = pa.schema(
    [
        ("opinion_id", pa.string()),
        ("scdb_id", pa.string()),
        ("type", pa.string()),
        ("author", pa.string()),
        ("text", pa.string()),
        ("text_version", pa.int32()),
    ]
)


def read_rows(raw: Path) -> list[Row]:
    """Everything matching needs, without loading the opinions themselves."""
    query = """
        select id, coalesce(case_name, case_name_full, ''), date_filed, coalesce(citations, []),
               coalesce(citation_count, 0),
               coalesce(list_sum(list_transform(opinions, lambda o: length(o.opinion_text))), 0)
        from read_parquet($files) where date_filed is not null
    """
    with duckdb.connect() as db:
        db.execute("set enable_progress_bar = false")
        found = db.execute(query, {"files": str(raw / "scotus_*.parquet")}).fetchall()
    return [
        Row(i, name, filed, tuple(cites), by, int(length))
        for i, name, filed, cites, by, length in found
    ]


def _opinions_in_file(job: tuple[Path, dict[int, list[Decision]]]) -> list[dict]:
    path, wanted = job
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("set enable_progress_bar = false")
        found = db.execute(
            "select id, opinions from read_parquet($p) where list_contains($ids, id)",
            {"p": str(path), "ids": list(wanted)},
        ).fetchall()
    out = []
    for row_id, source in found:
        for decision in wanted[row_id]:
            chosen = choose_opinions(source or [], decision.dissent_votes, decision.plurality)
            for number, opinion in enumerate(chosen):
                out.append(
                    {
                        "opinion_id": f"{decision.scdb_id}/{number}",
                        "scdb_id": decision.scdb_id,
                        "text_version": TEXT_VERSION,
                        **asdict(opinion),
                    }
                )
    return out


def write_opinions(raw: Path, out: Path, wanted: dict[int, list[Decision]]) -> list[dict]:
    """Write the opinions table and return it without the text, for the report."""
    summary = []
    jobs = [(path, wanted) for path in sorted(raw.glob("scotus_*.parquet"))]
    with pq.ParquetWriter(out, OPINION_SCHEMA, compression="zstd") as writer:
        with ProcessPoolExecutor(4) as pool:
            for opinions in pool.map(_opinions_in_file, jobs):
                writer.write_table(pa.Table.from_pylist(opinions, OPINION_SCHEMA))
                summary += [
                    {
                        **o,
                        "text": None,
                        "length": len(o["text"]),
                        "warning": o["type"] in (MAJORITY, PLURALITY) and says_i_dissent(o["text"]),
                    }
                    for o in opinions
                ]
    return summary


def report(
    decisions: list[Decision], matches: list[Match], missing: list[Decision], opinions: list[dict]
) -> dict:
    matched = {m.scdb_id for m in matches}
    decade = {d.scdb_id: d.decided.year // 10 * 10 for d in decisions}
    with_text = {o["scdb_id"] for o in opinions}
    with_court = {o["scdb_id"] for o in opinions if o["type"] in COURT_TYPES}
    by_decade = defaultdict(Counter)
    for d in decisions:
        by_decade[decade[d.scdb_id]]["decisions"] += 1
    for m in matches:
        by_decade[decade[m.scdb_id]]["matched"] += 1
    for case in with_text:
        by_decade[decade[case]]["with_text"] += 1
    characters = Counter()
    for o in opinions:
        characters[o["type"]] += o["length"]
        if o["type"] == "combined_unsplit":
            by_decade[decade[o["scdb_id"]]]["author_unclear"] += 1
    shared = Counter(m.row_id for m in matches)
    return {
        "cutoff": sources.CUTOFF,
        "opinions_revision": sources.COLD_REVISION,
        "text_version": TEXT_VERSION,
        "decisions": len(decisions),
        "matched": len(matches),
        "with_text": len(with_text),
        "matches_on_one_party_and_date": sum(m.names == "one" for m in matches),
        "match_method": dict(Counter(m.method for m in matches)),
        "matches_more_than_a_year_apart": sum(not m.same_year for m in matches),
        "decisions_sharing_a_row": sum(n for n in shared.values() if n > 1),
        "opinions": dict(Counter(o["type"] for o in opinions).most_common()),
        "characters": dict(characters.most_common()),
        "by_decade": {k: dict(v) for k, v in sorted(by_decade.items())},
        "court_texts_saying_i_dissent": sorted({o["scdb_id"] for o in opinions if o["warning"]}),
        "matched_without_court_opinion": [
            f"{d.scdb_id} {d.name}" for d in decisions if d.scdb_id in matched - with_court
        ],
        "missing": [f"{d.scdb_id} {d.name} {d.us_cite or d.sct_cite}" for d in missing],
    }


def build(data: Path) -> dict:
    raw, clean = data / "raw", data / "clean"
    clean.mkdir(parents=True, exist_ok=True)
    cutoff = date.fromisoformat(sources.CUTOFF)
    decisions = [
        d for path in sorted(raw.glob("scdb_*.zip")) for d in read_scdb(path) if d.decided <= cutoff
    ]
    rows = read_rows(raw)
    matches, missing = match(decisions, rows)

    decision_by_id = {d.scdb_id: d for d in decisions}
    row_by_id = {r.id: r for r in rows}
    wanted = defaultdict(list)
    cases = []
    for m in matches:
        decision, row = decision_by_id[m.scdb_id], row_by_id[m.row_id]
        wanted[m.row_id].append(decision)
        cases.append({**asdict(decision), **asdict(m), "citations": list(row.citations)})
    pq.write_table(pa.Table.from_pylist(cases), clean / "cases.parquet", compression="zstd")
    opinions = write_opinions(raw, clean / "opinions.parquet", dict(wanted))

    result = {"source_rows": len(rows), **report(decisions, matches, missing, opinions)}
    (clean / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean Supreme Court opinions.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--skip-download", action="store_true", help="use the files already there")
    options = parser.parse_args()
    raw = options.data / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    fetch.check_scdb(raw)  # first, because the other download is long
    if options.skip_download:
        fetch.check_revision(raw)
    else:
        fetch.fetch_opinions(raw)
    result = build(options.data)
    print(json.dumps({k: v for k, v in result.items() if k != "missing"}, indent=2))
    print(f"Decisions with no match: {len(result['missing'])}")


if __name__ == "__main__":
    main()
