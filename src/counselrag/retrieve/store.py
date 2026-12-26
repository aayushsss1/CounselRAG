"""The table of passages, and what is known about the opinion and decision each one is from.

The table holds positions only. Text is always read from the stored opinions, so what a model
sees is exactly what the opinion says at that place.
"""

import hashlib
import json
import re
from collections.abc import Collection, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..ingest.match import right_series
from .passages import PASSAGE_VERSION, split

SCHEMA = pa.schema([
    ("passage_id", pa.string()), ("opinion_id", pa.string()), ("case_id", pa.string()),
    ("start", pa.int32()), ("end", pa.int32()), ("text_version", pa.int32()),
    ("passage_version", pa.int32()),
])  # fmt: skip
OPINION_TYPES = {
    "majority": "opinion of the Court", "plurality": "plurality opinion",
    "concurrence": "concurring opinion", "dissent": "dissenting opinion",
    "concur_dissent": "opinion concurring in part and dissenting in part",
}  # fmt: skip
UNKNOWN_TYPE = "opinion type unknown"  # also for a text that may mix the Court with a dissent


@dataclass(frozen=True)
class Case:
    name: str
    citation: str
    decided: date
    citations: tuple[str, ...]  # all that are known, with the one above


def _connect() -> duckdb.DuckDBPyConnection:
    db = duckdb.connect(config={"threads": 4})
    db.execute("set enable_progress_bar = false")
    return db


def _rows(opinions: list[tuple]) -> list[dict]:
    return [
        {
            "passage_id": f"{opinion_id}/{number}", "opinion_id": opinion_id, "case_id": case_id,
            "start": start, "end": end, "text_version": version,
            "passage_version": PASSAGE_VERSION,
        }
        for opinion_id, case_id, version, text in opinions
        for number, (start, end) in enumerate(split(text))
    ]  # fmt: skip


def write_passages(data: Path, workers: int) -> None:
    with _connect() as db:
        opinions = db.execute(
            "select opinion_id, scdb_id, text_version, text from read_parquet($p) order by 1",
            {"p": str(data / "clean" / "opinions.parquet")},
        ).fetchall()
    out = data / "passages" / "passages.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    batches = [opinions[n : n + 2000] for n in range(0, len(opinions), 2000)]
    with ProcessPoolExecutor(workers) as pool, pq.ParquetWriter(out, SCHEMA) as writer:
        for rows in pool.map(_rows, batches):
            writer.write_table(pa.Table.from_pylist(rows, SCHEMA))


class Passages:
    """All passages by row number. Row n here is row n in every index."""

    def __init__(self, data: Path):
        self.folder = data / "passages"
        path = self.folder / "passages.parquet"
        sources = [data / "clean" / "cases.parquet", data / "clean" / "opinions.parquet"]
        self._fingerprint = _fingerprint([path, *sources])
        table = pq.read_table(path)
        self.ids = table["passage_id"].to_pylist()
        self.opinion_ids = table["opinion_id"].to_pylist()
        self.case_ids = table["case_id"].to_pylist()
        self._starts, self._ends = table["start"].to_pylist(), table["end"].to_pylist()

        self._opinions = str(sources[1])
        self._db = _connect()
        opinions = self._db.execute(
            "select opinion_id, type, text_version from read_parquet($p)", {"p": self._opinions}
        ).fetchall()
        self.types = {i: OPINION_TYPES.get(kind, UNKNOWN_TYPE) for i, kind, _ in opinions}
        cases = self._db.execute(
            """select scdb_id, name, coalesce(nullif(us_cite, ''), sct_cite), decided, us_cite,
               sct_cite, citations from read_parquet($p)""",
            {"p": str(sources[0])},
        ).fetchall()
        # The list of citations comes from the opinions and lacks the U.S. one of many decisions
        # after 2010. The other two come from SCDB.
        self.cases = {
            i: Case(
                name,
                cite,
                decided,
                tuple(dict.fromkeys(filter(None, [us, sct, *right_series(citations, decided)]))),
            )
            for i, name, cite, decided, us, sct, citations in cases
        }

        versions = [table[v].unique().to_pylist() for v in ("text_version", "passage_version")]
        if versions != [list({version for *_, version in opinions}), [PASSAGE_VERSION]]:
            raise ValueError(f"{path} was made from other texts or rules. Build it again.")

        number = {case_id: n for n, case_id in enumerate(self.cases)}
        self._case = np.array([number[case_id] for case_id in self.case_ids])
        self._number = number
        decided = np.array([case.decided for case in self.cases.values()], "datetime64[D]")
        self._decided = decided[self._case]

    def __len__(self) -> int:
        return len(self.ids)

    def sign(self, index: Path, **settings: str | int) -> None:
        """Note what an index was made from. With another table, or other settings, it would
        point at the wrong passages without any error."""
        made_from = {"passages": self._fingerprint, **settings}
        (index / "made_from.json").write_text(json.dumps(made_from, indent=2), "utf-8")

    def check(self, index: Path, **settings: str | int) -> None:
        note = index / "made_from.json"
        if not note.exists():
            raise FileNotFoundError(f"There is no index in {index}. Build it first.")
        if json.loads(note.read_text("utf-8")) != {"passages": self._fingerprint, **settings}:
            raise ValueError(f"{index} was made from other passages or settings. Delete it.")

    def allowed(
        self, case_ids: Collection[str] | None = None, before: date | str | int | None = None
    ) -> np.ndarray:
        """Which passages a search may return: true or false for every row.

        ``before`` leaves out decisions of that same day too.
        """
        rows = np.ones(len(self), bool)
        if case_ids is not None:
            case_ids = [case_ids] if isinstance(case_ids, str) else case_ids
            rows &= np.isin(self._case, [self._number.get(case_id, -1) for case_id in case_ids])
        if before is not None:
            rows &= self._decided < np.datetime64(_day(before), "D")
        return rows

    def texts(self, rows: Sequence[int]) -> list[str]:
        wanted = list({self.opinion_ids[row] for row in rows})
        opinions = dict(
            self._db.execute(
                """select opinion_id, text from read_parquet($p)
                   where opinion_id in (select unnest($ids))""",
                {"p": self._opinions, "ids": wanted},
            ).fetchall()
        )
        return [opinions[self.opinion_ids[n]][self._starts[n] : self._ends[n]] for n in rows]

    def headings(self, rows: Sequence[int]) -> list[str]:
        """A passage rarely names its own decision, so this line is embedded with it."""
        lines = []
        for row in rows:
            case = self.cases[self.case_ids[row]]
            name = case.name.title().replace(" V. ", " v. ")
            kind = self.types[self.opinion_ids[row]]
            lines.append(f"{name}, {case.citation} ({case.decided.year}), {kind}")
        return lines


def _fingerprint(files: Sequence[Path]) -> str:
    """The indexes hold names, citations and texts, so a change in any of these files counts."""
    hashes = []
    for path in files:
        with path.open("rb") as file:
            hashes.append(hashlib.file_digest(file, "sha256").hexdigest())
    return " ".join(hashes)


def _day(before: date | str | int) -> date:
    """A year alone means its first day. Anything that is not a date is refused, because a limit
    that is misread would let later decisions through without a word."""
    if isinstance(before, date):
        return before
    text = str(before)
    try:
        return date.fromisoformat(f"{text}-01-01" if re.fullmatch(r"\d{4}", text) else text)
    except ValueError:
        raise ValueError(
            f"before must be a year or a date such as 1954-05-17, not {text!r}"
        ) from None
