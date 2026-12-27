"""Find every citation of a Supreme Court decision: ``python -m counselrag.graph.build``.

Writes three tables to ``data/graph``: the decisions, the places where one is cited, and one
row for each opinion and decision it cites. The report says how each citation was matched and
how many were not.
"""

import argparse
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ..ingest.match import cite_key, right_series, same_name
from ..ingest.scdb import read_scdb
from ..ingest.sources import CUTOFF
from .cases import STRENGTH, CaseNode, Cases, link
from .citations import Mention, find, normal_key

EXTRACTOR = "citations-1"  # stored with every link; raise it when the rules change
ONE_LINE = 3000  # characters. Shorter source rows are mostly orders.
FOUND = pa.schema([
    ("opinion_id", pa.string()), ("start", pa.int32()), ("end", pa.int32()), ("form", pa.string()),
    ("reporter", pa.string()), ("volume", pa.int32()), ("page", pa.int32()), ("name", pa.string()),
    ("year", pa.int32()), ("parallel", pa.bool_()), ("order", pa.bool_()),
])  # fmt: skip
MENTIONS = pa.schema([
    ("citing", pa.string()), *FOUND, ("cited", pa.string()), ("how", pa.string()),
])  # fmt: skip


def keys(citations: list[str]) -> tuple[tuple[str, int, int], ...]:
    found = set()
    for citation in citations:
        if parts := cite_key(citation or ""):
            volume, reporter, page = parts
            if key := normal_key(volume, reporter.capitalize(), page):
                found.add(key)
    return tuple(sorted(found))


def load_cases(raw: Path, clean: Path) -> list[CaseNode]:
    """Every decision SCDB lists, and every other source row that could be cited."""
    cutoff = date.fromisoformat(CUTOFF)
    with duckdb.connect() as db:
        db.execute("set enable_progress_bar = false")
        sizes = dict(
            db.execute(
                "select scdb_id, sum(length(text)) from read_parquet($p) group by 1",
                {"p": str(clean / "opinions.parquet")},
            ).fetchall()
        )
        matched = {
            case_id: (row_id, citations or [])
            for case_id, row_id, citations in db.execute(
                "select scdb_id, row_id, citations from read_parquet($p)",
                {"p": str(clean / "cases.parquet")},
            ).fetchall()
        }
        rows = db.execute(
            """select id, coalesce(case_name, case_name_full, ''), date_filed,
                      coalesce(citations, []),
                      coalesce(list_max(list_transform(opinions, o -> length(o.opinion_text))), 0)
               from read_parquet($p) where date_filed is not null""",
            {"p": str(raw / "scotus_*.parquet")},
        ).fetchall()
    nodes = []
    for path in sorted(raw.glob("scdb_*.zip")):
        for d in read_scdb(path):
            if d.decided <= cutoff:
                _, more = matched.get(d.scdb_id, (None, []))
                known = keys([d.us_cite, d.sct_cite, *right_series(more, d.decided)])
                size = int(sizes.get(d.scdb_id, 0))
                nodes.append(CaseNode(d.scdb_id, d.name, d.decided, known, True, size))
    used = {row_id for row_id, _ in matched.values()}
    listed = defaultdict(list)
    for node in nodes:
        for key in node.keys:
            listed[key].append(node)
    for number, name, filed, citations, size in rows:
        if number not in used and (known := keys(right_series(citations, filed))):
            node = CaseNode(f"cl:{number}", name, filed, known, False, int(size))
            if not _is_copy(node, int(size), listed):
                nodes.append(node)
    return nodes


def _is_copy(node: CaseNode, size: int, listed: dict[tuple, list[CaseNode]]) -> bool:
    """Whether a source row is a second copy of a decision that SCDB lists."""
    for other in {n.case_id: n for key in node.keys for n in listed.get(key, ())}.values():
        if abs(node.decided - other.decided) <= timedelta(days=366):
            same = same_name(node.name, other.name)
            if same == "both" or (same == "one" and size > ONE_LINE):
                return True
    return False


def _find(batch: list[tuple[str, str]]) -> list[dict]:
    logging.disable(logging.WARNING)  # the library warns about each overlap it settles
    return [
        {"opinion_id": opinion_id, **asdict(mention)}
        for opinion_id, text in batch
        for mention in find(text)
    ]


def find_all(clean: Path, out: Path, workers: int) -> None:
    """The slow step, about six minutes. It needs no list of cases, so it is kept in a file."""
    with duckdb.connect() as db:
        db.execute("set enable_progress_bar = false")
        opinions = db.execute(
            "select opinion_id, text from read_parquet($p) order by length(text) desc",
            {"p": str(clean / "opinions.parquet")},
        ).fetchall()
    parts = len(opinions) // 40 + 1
    with ProcessPoolExecutor(workers) as pool, pq.ParquetWriter(out, FOUND) as writer:
        for found in pool.map(_find, [opinions[n::parts] for n in range(parts)]):
            writer.write_table(pa.Table.from_pylist(found, FOUND))


def link_all(clean: Path, found: Path, cases: Cases) -> list[dict]:
    """The quick step: decide what each citation means."""
    with duckdb.connect() as db:
        db.execute("set enable_progress_bar = false")
        about = dict(
            db.execute(
                "select opinion_id, scdb_id from read_parquet($p)",
                {"p": str(clean / "opinions.parquet")},
            ).fetchall()
        )
        rows = db.execute(
            "select * from read_parquet($p) order by opinion_id, start", {"p": str(found)}
        ).fetchall()
    out = []
    for opinion_id, group in groupby(rows, key=lambda row: row[0]):
        citing = about[opinion_id]
        mentions = [Mention(*row[1:]) for row in group]
        for x in link(mentions, cases, citing, cases.by_id[citing].decided):
            if x.mention.form != "other":
                out.append({
                    "opinion_id": opinion_id, "citing": citing, **asdict(x.mention),
                    "cited": x.case_id, "how": x.how,
                })  # fmt: skip
    return out


def report(mentions: list[dict], decided: dict[str, date]) -> dict:
    by_era = defaultdict(Counter)
    for m in mentions:
        if m["form"] == "full" and not m["parallel"] and m["how"] not in ("itself", "an order"):
            era = by_era[decided[m["citing"]].year // 25 * 25]
            era["full citations"] += 1
            era["matched"] += m["cited"] is not None
            era["without a page"] += m["page"] is None
    for era in by_era.values():
        era["share matched"] = round(era["matched"] / era["full citations"], 3)
    return {
        "extractor": EXTRACTOR,
        "mentions": dict(Counter(m["form"] for m in mentions).most_common()),
        "how": {
            form: dict(Counter(m["how"] for m in mentions if m["form"] == form).most_common())
            for form in ("full", "short", "supra", "id")
        },
        "by period": {str(k): dict(v) for k, v in sorted(by_era.items())},
        "opinions citing a decision": len({m["opinion_id"] for m in mentions if m["cited"]}),
        "links": len({(m["opinion_id"], m["cited"]) for m in mentions if m["cited"]}),
        "decisions cited": len({m["cited"] for m in mentions if m["cited"]}),
        "decisions cited that SCDB does not list": len(
            {m["cited"] for m in mentions if (m["cited"] or "").startswith("cl:")}
        ),
    }


def build(data: Path, workers: int, relink: bool = False) -> dict:
    raw, clean, out = data / "raw", data / "clean", data / "graph"
    out.mkdir(exist_ok=True)
    if not relink:
        find_all(clean, out / "found.parquet", workers)
    cases = Cases(load_cases(raw, clean))
    nodes = cases.by_id
    mentions = link_all(clean, out / "found.parquet", cases)
    result = report(mentions, {i: node.decided for i, node in nodes.items()})
    pq.write_table(pa.Table.from_pylist(mentions, MENTIONS), out / "mentions.parquet")
    cited = {m["cited"] for m in mentions}
    pq.write_table(
        pa.Table.from_pylist([
            {"case_id": n.case_id, "name": n.name, "decided": n.decided, "listed": n.listed,
             "citations": [f"{volume} {reporter} {page}" for reporter, volume, page in n.keys]}
            for n in nodes.values() if n.listed or n.case_id in cited
        ]),
        out / "cases.parquet",
    )  # fmt: skip
    links = defaultdict(list)
    for m in mentions:
        if m["cited"]:
            links[m["opinion_id"], m["cited"]].append(m["how"])
    pq.write_table(
        pa.Table.from_pylist([
            {"opinion_id": opinion, "cited": case, "times": len(hows), "extractor": EXTRACTOR,
             "how": min((how for how in hows if how in STRENGTH), key=STRENGTH.index)}
            for (opinion, case), hows in sorted(links.items())
        ]),
        out / "cites.parquet",
    )  # fmt: skip
    (out / "citations_report.json").write_text(json.dumps(result, indent=2), "utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--relink", action="store_true", help="only match again, in seconds")
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.workers, args.relink), indent=2))


if __name__ == "__main__":
    main()
