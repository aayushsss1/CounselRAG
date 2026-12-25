"""Choose controls: decisions never overruled that otherwise look like the overruled ones.

Each control matches one overruled case on decade, issue area, whether anyone dissented, and
how often the Court had cited it before the overruling. Without that, a model could tell the
two kinds apart by age or fame alone.
"""

import csv
import io
import math
import random
import zipfile
from collections.abc import Iterable, Mapping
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
    "323 U.S. 214": "disputed: repudiated in Trump v. Hawaii (2018) without a formal overruling",
    "494 U.S. 652": "overruled by Citizens United (2010) but missing from the table",
}
HARD_SHARE = 0.4  # the design asks for at least 0.25, and some are lost when they are read


@dataclass(frozen=True)
class Features:
    case_id: str
    decided: date
    issue_area: str
    dissent: bool
    hard: bool  # a later opinion uses overruling language near its citation


@dataclass(frozen=True)
class Pair:
    overruled: str
    control: str
    as_of: date  # the overruling date, at which citations were compared
    cited: int
    control_cited: int
    same_issue: bool
    hard: bool


def read_issue_areas(archives: Iterable[Path]) -> dict[str, str]:
    """Broad subject codes from SCDB. Used to match controls, and never published."""
    areas = {}
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".csv"))
            for row in csv.DictReader(io.StringIO(decode(archive.read(name)))):
                areas[row["caseId"]] = row["issueArea"].strip()
    return areas


def choose(
    overruled: Mapping[str, tuple[Features, date]],
    pool: Iterable[Features],
    cited: CitedBefore,
    seed: int,
    keep: Iterable[Pair] = (),
    hard_share: float = HARD_SHARE,
) -> list[Pair]:
    """One control for each overruled case. ``keep`` holds earlier pairs that passed reading."""
    pairs = {pair.overruled: pair for pair in keep}
    used = {pair.control for pair in pairs.values()} | set(overruled)
    by_decade: dict[int, list[Features]] = {}
    for case in pool:
        if case.case_id not in used:
            by_decade.setdefault(case.decided.year // 10, []).append(case)
    rng = random.Random(seed)
    order = sorted(overruled)
    hard = set(rng.sample(order, round(hard_share * len(order))))
    jitter = {case.case_id: rng.random() for cases in by_decade.values() for case in cases}
    counts = {i: cited.count(i, when) for i, (_, when) in overruled.items()}
    for case_id in sorted(order, key=lambda i: (-counts[i], i)):  # famous cases first
        if case_id in pairs:
            continue
        case, when = overruled[case_id]

        def distance(other: Features) -> tuple:
            theirs = cited.count(other.case_id, when)  # noqa: B023
            ratio = abs(math.log2((1 + theirs) / (1 + counts[case_id])))  # noqa: B023
            mismatch = (other.issue_area != case.issue_area) + (other.dissent != case.dissent)  # noqa: B023
            return (ratio > 1) + mismatch, ratio, jitter[other.case_id]

        near = [
            other
            for other in by_decade.get(case.decided.year // 10, [])
            if other.case_id not in used and other.decided < when
        ]
        if case_id in hard:
            near = [other for other in near if other.hard] or near
        if not near:
            continue
        best = min(near, key=distance)
        used.add(best.case_id)
        pairs[case_id] = Pair(
            overruled=case_id,
            control=best.case_id,
            as_of=when,
            cited=counts[case_id],
            control_cited=cited.count(best.case_id, when),
            same_issue=best.issue_area == case.issue_area,
            hard=best.hard,
        )
    return [pairs[i] for i in order if i in pairs]
