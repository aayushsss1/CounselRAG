"""Compare our links with CourtListener's: ``python -m counselrag.graph.check_links``.

CourtListener publishes a map of which opinion cites which. It was made with other matching
rules, so where the two agree a link is very likely right, and where they differ one of them has
made a mistake. Both use the ``eyecite`` library to find citations, so a form that the library
does not know can be missing from both.
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import duckdb

THEIRS = "supreme_court_citations.parquet"  # made by counselrag.evals.build
# The notice printed before each syllabus cites this case (United States v. Detroit Timber).
# CourtListener counts it for every decision, but the Court is not citing anything there.
NOTICE = "200 U.S. 321"


def pairs(data: Path) -> tuple[set, set, dict[int, date]]:
    """Which source row cites which, by our links and by theirs, among decisions SCDB lists.

    Rows are compared, because 17 rows hold two decisions that were reported together.
    """
    raw, clean, graph = data / "raw", data / "clean", data / "graph"
    with duckdb.connect() as db:
        db.execute("set enable_progress_bar = false")
        decided = dict(
            db.execute(
                f"select row_id, min(decided) from '{clean}/cases.parquet' group by 1"
            ).fetchall()
        )
        ours = db.execute(f"""
            select distinct a.row_id, b.row_id from '{graph}/mentions.parquet' m
            join '{clean}/cases.parquet' a on a.scdb_id = m.citing
            join '{clean}/cases.parquet' b on b.scdb_id = m.cited
            where a.row_id <> b.row_id
        """).fetchall()
        theirs = db.execute(f"""
            with opinion as (
                select id, unnest(opinions).opinion_id as number from '{raw}/scotus_*.parquet'
                where id in (select row_id from '{clean}/cases.parquet')
            )
            select distinct a.id, b.id
            from '{raw}/{THEIRS}' m
            join opinion a on a.number = m.citing join opinion b on b.number = m.cited
            where a.id <> b.id
        """).fetchall()

    def usable(found: list[tuple[int, int]]) -> set[tuple[int, int]]:
        return {
            (a, b)
            for a, b in found
            if a in decided and b in decided and decided[b] <= decided[a] + timedelta(days=31)
        }

    return usable(ours), usable(theirs), decided


def compare(data: Path) -> dict:
    ours, theirs, decided = pairs(data)
    with duckdb.connect() as db:
        notice = db.execute(
            "select row_id from read_parquet($p) where us_cite = $c",
            {"p": str(data / "clean" / "cases.parquet"), "c": NOTICE},
        ).fetchone()
    from_notice = {pair for pair in theirs - ours if notice and pair[1] == notice[0]}
    theirs = theirs - from_notice
    eras = defaultdict(Counter)
    for name, found in (("both", ours & theirs), ("only ours", ours - theirs),
                        ("only theirs", theirs - ours),
                        ("notice before the syllabus", from_notice)):  # fmt: skip
        for citing, _ in found:
            eras[decided[citing].year // 25 * 25][name] += 1
            eras["all"][name] += 1
    return {
        str(era): {
            **counts,
            "of theirs, found by us": round(
                counts["both"] / max(1, counts["both"] + counts["only theirs"]), 3
            ),
            "of ours, found by them": round(
                counts["both"] / max(1, counts["both"] + counts["only ours"]), 3
            ),
        }
        for era, counts in sorted(eras.items(), key=lambda x: str(x[0]))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    print(json.dumps(compare(parser.parse_args().data), indent=2))


if __name__ == "__main__":
    main()
