"""Count how often the Supreme Court had cited a decision by a given date.

Controls are matched to overruled cases on this number. It comes from CourtListener's
citation map and not from our own extraction, so the test set is not shaped by the graph
being tested. Only citations by the Supreme Court count: the dates of other courts'
opinions are in a separate file of 55 GB.
"""

import bz2
from bisect import bisect_left
from collections import defaultdict
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

FILE = "citation-map-2026-09-30.csv.bz2"
URL = f"https://com-courtlistener-storage.s3-us-west-2.amazonaws.com/bulk-data/{FILE}"
SHA256 = "a992c9272fc9b5b8629189e78a6106e1d20d76c2cbfde4c30dbd610b2fc8deab"


def keep_known(source: Path, destination: Path, opinion_ids: set[int]) -> int:
    """Keep the citations between opinions we hold. The whole map has over 70 million."""
    known = pa.array(sorted(opinion_ids), pa.int64())
    kept = []
    with bz2.open(source) as stream:
        for batch in csv.open_csv(stream, csv.ReadOptions(block_size=1 << 25)):
            columns = [batch["citing_opinion_id"], batch["cited_opinion_id"]]
            mask = pc.and_(*(pc.is_in(column, value_set=known) for column in columns))
            table = pa.table({"citing": columns[0], "cited": columns[1]}).filter(mask)
            kept.append(table)
    table = pa.concat_tables(kept)
    pq.write_table(table, destination)
    return len(table)


class CitedBefore:
    """How many different decisions of the Court had cited a case before a date."""

    def __init__(self, links: list[tuple[str, date, str]]):
        """Each link is (citing case, date it was decided, cited case)."""
        first = {(citing, cited): when for citing, when, cited in links if citing != cited}
        self.dates = defaultdict(list)
        for (_, cited), when in first.items():
            self.dates[cited].append(when)
        for dates in self.dates.values():
            dates.sort()

    def count(self, case_id: str, before: date) -> int:
        return bisect_left(self.dates.get(case_id, []), before)


def load(raw: Path, cases: Path, links: Path) -> CitedBefore:
    """Join opinion numbers to decisions through the source rows they came from."""
    return CitedBefore(
        duckdb.sql(f"""
            with opinion as (
                select k.scdb_id, k.decided, unnest(r.opinions).opinion_id as opinion_id
                from read_parquet('{raw}/scotus_*.parquet') r
                join read_parquet('{cases}') k on k.row_id = r.id
            )
            select distinct a.scdb_id, a.decided, b.scdb_id
            from read_parquet('{links}') l
            join opinion a on a.opinion_id = l.citing
            join opinion b on b.opinion_id = l.cited
        """).fetchall()
    )
