"""Read the Supreme Court Database (SCDB), keeping only fields the system may see.

SCDB also records which decisions altered precedent and how each case was decided. Those are
answers in the benchmark, so they are never loaded here. See docs/DESIGN.md.
"""

import csv
import io
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

PLURALITY = "7"  # decisionType code for "judgment of the Court" without a majority opinion


@dataclass(frozen=True)
class Decision:
    scdb_id: str
    name: str
    decided: date
    term: int
    us_cite: str
    sct_cite: str
    docket: str
    plurality: bool
    dissent_votes: int | None


def _decode(raw: bytes) -> str:
    """The modern file is UTF-8. The legacy file contains a few Windows-1252 characters."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def read_scdb(path: Path) -> list[Decision]:
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        text = _decode(archive.read(name))
    return [
        Decision(
            scdb_id=row["caseId"],
            name=row["caseName"].strip(),
            decided=datetime.strptime(row["dateDecision"], "%m/%d/%Y").date(),
            term=int(row["term"]),
            us_cite=row["usCite"].strip(),
            sct_cite=row["sctCite"].strip(),
            docket=row["docket"].strip(),
            plurality=row["decisionType"].strip() == PLURALITY,
            dissent_votes=int(row["minVotes"]) if row["minVotes"].strip() else None,
        )
        for row in csv.DictReader(io.StringIO(text))
    ]
