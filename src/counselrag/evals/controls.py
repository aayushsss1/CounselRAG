"""Choose controls: decisions never overruled that otherwise look like the overruled ones.

Each control matches one overruled case on age, issue area, votes and opinions on each side,
length, and how often the Court cited it before the overruling and in all. Without that, a
model could tell the two kinds apart by age, controversy or fame. ``balance.py`` checks it.
"""

import csv
import io
import math
import random
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..ingest.scdb import decode
from .citations import CitedBefore

# Decisions that must not be used as "never overruled", beyond those in the official table.
NOT_CONTROLS = {
    "467 U.S. 837": "overruled after the cutoff (Loper Bright, 2024)",
    "539 U.S. 306": "widely read as overruled after the cutoff (SFFA v. Harvard, 2023)",
    "403 U.S. 602": "described by the Court as abandoned after the cutoff (Kennedy, 2022)",
    "295 U.S. 602": "challenged after the cutoff (Trump v. Slaughter)",
    "533 U.S. 431": "challenged after the cutoff (NRSC v. FEC)",
    "494 U.S. 652": "overruled by Citizens United (2010) but missing from the table",
}
KEEP = 2.5  # an earlier pair further apart than this is matched again
HARD_SHARE = 0.4  # the design asks for at least 0.25, and some are lost when they are read


@dataclass(frozen=True)
class Features:
    case_id: str
    decided: date
    issue_area: str
    dissent_votes: int
    opinions: int
    length: int  # characters in all opinions
    hard: bool  # a later opinion uses overruling language near its citation


@dataclass(frozen=True)
class Pair:
    overruled: str
    control: str
    as_of: date  # the overruling date, at which citations were compared
    cited: int
    control_cited: int
    distance: float
    hard: bool


def read_column(archives: Iterable[Path], column: str) -> dict[str, str]:
    """One SCDB field for every decision. For evaluation only, and never published."""
    found = {}
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".csv"))
            for row in csv.DictReader(io.StringIO(decode(archive.read(name)))):
                found[row["caseId"]] = row[column].strip()
    return found


def distance(case: Features, other: Features, when: date, end: date, cited: CitedBefore) -> float:
    """How different two decisions look. Below about 2 they are hard to tell apart."""

    def ratio(x: float, y: float) -> float:
        return abs(math.log2((1 + x) / (1 + y)))

    before = ratio(cited.count(case.case_id, when), cited.count(other.case_id, when))
    in_all = ratio(cited.count(case.case_id, end), cited.count(other.case_id, end))
    return (
        (case.issue_area != other.issue_area)
        + 0.5 * abs(case.dissent_votes - other.dissent_votes)
        + 0.7 * abs(case.opinions - other.opinions)
        + 0.5 * ratio(case.length, other.length)
        + before
        + in_all
        + abs(case.decided.year - other.decided.year) / 10
    )


def make_pair(case: Features, other: Features, when: date, end: date, cited: CitedBefore) -> Pair:
    return Pair(
        overruled=case.case_id,
        control=other.case_id,
        as_of=when,
        cited=cited.count(case.case_id, when),
        control_cited=cited.count(other.case_id, when),
        distance=round(distance(case, other, when, end, cited), 2),
        hard=other.hard,
    )


def choose(
    overruled: Mapping[str, tuple[Features, date]],
    pool: Iterable[Features],
    cited: CitedBefore,
    end: date,
    seed: int,
    keep: Iterable[Pair] = (),
    allowed: Callable[[str, str], bool] = lambda overruled, control: True,
    hard_share: float = HARD_SHARE,
) -> list[Pair]:
    """One control for each overruled case.

    ``keep`` holds earlier pairs to leave alone. ``allowed`` is asked last, because it reads
    the passages about a candidate, and that is slow.
    """
    pairs = {pair.overruled: pair for pair in keep}
    used = {pair.control for pair in pairs.values()} | set(overruled)
    by_decade: dict[int, list[Features]] = {}
    for case in pool:
        if case.case_id not in used:
            by_decade.setdefault(case.decided.year // 10, []).append(case)
    order = sorted(overruled)
    hard = set(random.Random(seed).sample(order, round(hard_share * len(order))))
    fame = {i: cited.count(i, when) for i, (_, when) in overruled.items()}
    for case_id in sorted(order, key=lambda i: (-fame[i], i)):  # famous cases first
        if case_id in pairs:
            continue
        case, when = overruled[case_id]
        near = [
            other
            for other in by_decade.get(case.decided.year // 10, [])
            if other.case_id not in used and other.decided < when
        ]
        if case_id in hard:
            near = [other for other in near if other.hard] or near
        ranked = sorted((distance(case, o, when, end, cited), o.case_id, o) for o in near)
        other = next((o for _, _, o in ranked if allowed(case_id, o.case_id)), None)
        if other:
            used.add(other.case_id)
            pairs[case_id] = make_pair(case, other, when, end, cited)
    return [pairs[i] for i in order if i in pairs]
