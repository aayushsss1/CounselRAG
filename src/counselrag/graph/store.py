"""Load the graph into a database: ``python -m counselrag.graph.store``.

The Parquet tables stay the source of truth, so the database can be deleted and built again at
any time. This is the benchmark graph: its overruling links come from opinion texts only.

Nothing outside this file knows which database is used. The tools see only ``Graph`` and its
four questions: ``cases``, ``citing``, ``cited`` and ``overrulings``. To use DuckDB instead,
rewrite ``Graph`` and ``_write``. The checks and the tools stay as they are.
"""

import argparse
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import ladybug
import pyarrow as pa
import pyarrow.parquet as pq

NAME = "benchmark.lbug"
THREADS = 4

# Overruling extraction writes this table to ``data/graph/overrulings.parquet``: one row for each
# passage that says a decision was overruled. Passages about the same decision are not merged,
# because each has its own date and author, and the tools say who reported an overruling and when.
HIDDEN = "(names a decision of the test part)"  # in place of evidence that nobody may read yet
OVERRULINGS = pa.schema([
    ("overruled", pa.string()),  # case id
    ("overruling", pa.string()),  # case id, or empty if the passage does not name the decision
    ("opinion_id", pa.string()),  # the opinion that contains the passage
    ("start", pa.int32()), ("end", pa.int32()),  # characters in the stored text of that opinion
    ("evidence", pa.string()),  # the passage, as short as it can be and still show the overruling
    ("scope", pa.string()),  # "whole", "part" or "unclear"
    ("confidence", pa.float64()),  # from 0 to 1
    ("extractor", pa.string()),  # version of the rules or model
])  # fmt: skip

# Every column after the two ends of an edge must have its place in the queries of ``_ROWS``.
_TABLES = {
    "CaseNode": """NODE TABLE CaseNode(case_id STRING PRIMARY KEY, name STRING, decided DATE,
        listed BOOLEAN, citations STRING[], source_row INT64)""",
    "Opinion": "NODE TABLE Opinion(opinion_id STRING PRIMARY KEY, type STRING, author STRING)",
    "HAS_OPINION": "REL TABLE HAS_OPINION(FROM CaseNode TO Opinion, ONE_MANY)",
    "CITES": "REL TABLE CITES(FROM Opinion TO CaseNode, times INT64, how STRING, extractor STRING)",
    "OVERRULES": """REL TABLE OVERRULES(FROM CaseNode TO CaseNode, opinion_id STRING,
        signal STRING, scope STRING, evidence STRING, confidence DOUBLE, extractor STRING)""",
    "DESCRIBED_AS_OVERRULED": """REL TABLE DESCRIBED_AS_OVERRULED(FROM Opinion TO CaseNode,
        overruling STRING, scope STRING, evidence STRING, confidence DOUBLE, extractor STRING)""",
}
_ROWS = {
    # A source row with two decisions has the citations of both, so a case's own comes first.
    "CaseNode": """
        with own as (
            select scdb_id, row_id,
                   regexp_replace(coalesce(us_cite, ''), '[^0-9A-Z ]', '', 'g') as cite
            from matched
        )
        select case_id, name, decided, listed,
               list_filter(citations, lambda x: x = coalesce(cite, ''))
               || list_filter(citations, lambda x: x <> coalesce(cite, '')),
               row_id
        from cases left join own on scdb_id = case_id order by case_id""",
    "Opinion": "select opinion_id, type, author from opinions order by opinion_id",
    "HAS_OPINION": "select scdb_id, opinion_id from opinions order by opinion_id",
    "CITES": "select opinion_id, cited, times, how, extractor from cites order by all",
    "OVERRULES": """
        select overruling, overruled, opinion_id,
               if(scdb_id = overruling, 'own words', 'later opinion'),
               scope, evidence, confidence, extractor
        from overrulings join opinions using (opinion_id)
        where overruling is not null order by overruled, overruling, opinion_id, start""",
    "DESCRIBED_AS_OVERRULED": """
        select opinion_id, overruled, overruling, scope, evidence, confidence, extractor
        from overrulings join opinions using (opinion_id)
        where scdb_id is distinct from overruling order by overruled, opinion_id, start""",
}
# The overruled decision must be the oldest, and nobody can describe an overruling to come.
_IMPOSSIBLE = """
    select r.overruled, r.overruling, r.opinion_id, r.scope from overrulings r
    left join opinions o using (opinion_id)
    left join cases here on here.case_id = o.scdb_id
    left join cases old on old.case_id = r.overruled
    left join cases new on new.case_id = r.overruling
    where not coalesce(
        old.decided < here.decided
        and (r.overruling is null
             or (old.decided < new.decided and new.decided <= here.decided))
        and r.scope in ('whole', 'part', 'unclear'), false)"""


@dataclass(frozen=True)
class Case:
    case_id: str
    name: str
    decided: date
    listed: bool  # by SCDB. The others are source rows that an opinion cites.
    citations: tuple[str, ...]  # such as "763 US 537", its own U.S. citation first
    source_row: int | None  # cases with the same row share one text. Empty if there is no text.
    times_cited: int  # in how many opinions


@dataclass(frozen=True)
class Link:
    """One opinion citing one case, seen from either end."""

    case_id: str  # the case at the other end
    opinion_type: str
    author: str
    times: int
    how: str | None  # how the citation was matched to the case, such as "page and name"


@dataclass(frozen=True)
class Statement:
    """One passage that says a case was overruled."""

    overruling: str | None
    said_in: str  # the case whose opinion contains the passage
    opinion_type: str
    scope: str
    evidence: str
    confidence: float


class Graph:
    """The only way to the data. It opens for reading, so several programs can use it at once."""

    def __init__(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m counselrag.graph.store")
        self._database = ladybug.Database(path, read_only=True, max_num_threads=THREADS)
        self._connection = ladybug.Connection(self._database)
        tables = {row[0] for row in self._ask("CALL show_tables() RETURN name")}
        self.has_overrulings = "OVERRULES" in tables

    def close(self) -> None:
        self._connection.close()
        self._database.close()

    def _ask(self, query: str, **values) -> list[list]:
        return self._connection.execute(query, values).get_all()

    def cases(self) -> list[Case]:
        rows = self._ask(
            """MATCH (c:CaseNode) OPTIONAL MATCH (c)<-[r:CITES]-(:Opinion)
               RETURN c.case_id, c.name, c.decided, c.listed, c.citations, c.source_row, count(r)
               ORDER BY c.case_id"""
        )
        return [Case(*row[:4], tuple(row[4]), *row[5:]) for row in rows]

    def citing(self, case_id: str) -> list[Link]:
        """The opinions that cite a case. The other end is the case each belongs to."""
        rows = self._ask(
            """MATCH (:CaseNode {case_id: $id})<-[r:CITES]-(o:Opinion)<-[:HAS_OPINION]-(c:CaseNode)
               RETURN c.case_id, o.type, o.author, r.times, r.how ORDER BY o.opinion_id""",
            id=case_id,
        )
        return [Link(*row) for row in rows]

    def cited(self, case_id: str) -> list[Link]:
        """What the opinions of a case cite. The other end is the cited case."""
        rows = self._ask(
            """MATCH (:CaseNode {case_id: $id})-[:HAS_OPINION]->(o:Opinion)-[r:CITES]->(c:CaseNode)
               RETURN c.case_id, o.type, o.author, r.times, r.how
               ORDER BY o.opinion_id, c.case_id""",
            id=case_id,
        )
        return [Link(*row) for row in rows]

    def overrulings(self, case_id: str) -> list[Statement]:
        """Every passage saying that a case was overruled, whatever its date."""
        own = self._ask(
            """MATCH (:CaseNode {case_id: $id})<-[r:OVERRULES]-(c:CaseNode)
                     -[:HAS_OPINION]->(o:Opinion) WHERE o.opinion_id = r.opinion_id
               RETURN c.case_id, c.case_id, o.type, r.scope, r.evidence, r.confidence""",
            id=case_id,
        )
        later = self._ask(
            """MATCH (:CaseNode {case_id: $id})<-[r:DESCRIBED_AS_OVERRULED]-(o:Opinion)
                     <-[:HAS_OPINION]-(c:CaseNode)
               RETURN r.overruling, c.case_id, o.type, r.scope, r.evidence, r.confidence""",
            id=case_id,
        )
        return [Statement(*row) for row in own + later]


def _read(data: Path) -> dict[str, pa.Table]:
    """The rows of each node and edge table. The last two are left out if nothing wrote them."""
    overrulings = data / "graph/overrulings.parquet"
    with duckdb.connect(config={"threads": THREADS}) as db:
        db.execute("set enable_progress_bar = false")
        for view, file in (("cases", "graph/cases"), ("cites", "graph/cites"),
                           ("matched", "clean/cases"), ("opinions", "clean/opinions")):  # fmt: skip
            rows = db.read_parquet(str(data / f"{file}.parquet"))
            if view == "cites" and "how" not in rows.columns:  # an older table
                rows = rows.project("*, null::varchar as how")
            rows.create_view(view)
        names = ["CaseNode", "Opinion", "HAS_OPINION", "CITES"]
        if overrulings.exists():
            table = pq.read_table(overrulings, columns=OVERRULINGS.names).cast(OVERRULINGS)
            db.register("overrulings", table)
            if wrong := db.execute(_IMPOSSIBLE).fetchall():
                raise ValueError(f"{len(wrong)} impossible overrulings, such as {wrong[0]}")
            names = list(_TABLES)
        return {name: db.sql(_ROWS[name]).to_arrow_table() for name in names}


def _write(tables: dict[str, pa.Table], out: Path) -> None:
    """Build beside the old database and then swap, so that a failure leaves the old one."""
    out.parent.mkdir(parents=True, exist_ok=True)
    new = out.with_name(out.name + ".new")
    for left in (new, new.with_name(new.name + ".wal")):
        left.unlink(missing_ok=True)
    with (
        ladybug.Database(new, max_num_threads=THREADS) as database,
        ladybug.Connection(database) as connection,
    ):
        for name, rows in tables.items():
            connection.execute(f"CREATE {_TABLES[name]}")
            connection.execute(f"COPY {name} FROM $rows", {"rows": rows})
    new.replace(out)


def build(data: Path, out: Path) -> dict:
    start = time.perf_counter()
    tables = _read(data)
    _write(tables, out)
    return {
        "rows": {name: rows.num_rows for name, rows in tables.items()},
        "seconds": round(time.perf_counter() - start, 2),
        "megabytes": round(out.stat().st_size / 1e6, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, help="in the data folder if left out")
    args = parser.parse_args()
    out = args.out or args.data / "graph" / NAME
    print(json.dumps(build(args.data, out), indent=2))


if __name__ == "__main__":
    main()
