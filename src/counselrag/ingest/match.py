"""Match each known Supreme Court decision to one row of the opinions dataset.

A citation is a volume and a page, and several short decisions can start on the same page. So a
shared citation is not enough: the party names must agree too. A decision without a trustworthy
match is reported as missing, because wrong text would do more harm than no text.
"""

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from difflib import SequenceMatcher
from functools import cache

from .scdb import Decision

_CITE = re.compile(r"^\s*(\d+)\s+(\D+?)\s+(\d+)\s*$")

# Words that many unrelated cases share. They only count when a name has nothing else.
_COMMON = set(
    "UNITED STATES STATE THE AND FOR VERSUS ALS INC LTD CORP COMPANY CORPORATION REL PARTE "
    "MATTER CITY COUNTY TOWN BOARD COMMISSION COMMISSIONER COMMISSIONERS SECRETARY DEPARTMENT "
    "DISTRICT DIRECTOR WARDEN ADMINISTRATOR EXECUTOR COLLECTOR ATTORNEY GENERAL OTHERS ANOTHER "
    "RAILROAD RAILWAY BANK NATIONAL INSURANCE ASSOCIATION UNION INTERNAL REVENUE "
    "ALABAMA ALASKA ARIZONA ARKANSAS CALIFORNIA COLORADO CONNECTICUT DELAWARE FLORIDA GEORGIA "
    "HAWAII IDAHO ILLINOIS INDIANA IOWA KANSAS KENTUCKY LOUISIANA MAINE MARYLAND MASSACHUSETTS "
    "MICHIGAN MINNESOTA MISSISSIPPI MISSOURI MONTANA NEBRASKA NEVADA NEW HAMPSHIRE JERSEY MEXICO "
    "YORK NORTH SOUTH CAROLINA DAKOTA OHIO OKLAHOMA OREGON PENNSYLVANIA RHODE ISLAND TENNESSEE "
    "TEXAS UTAH VERMONT VIRGINIA WASHINGTON WEST WISCONSIN WYOMING".split()
)
_NEARBY = 5  # days between two sources' dates for the same decision


@dataclass(frozen=True)
class Row:
    """The parts of a dataset row needed for matching."""

    id: int
    name: str
    filed: date
    citations: tuple[str, ...]
    cited_by: int
    text_length: int


@dataclass(frozen=True)
class Match:
    scdb_id: str
    row_id: int
    method: str  # "only", "rules", "longest" or "name_and_date"
    candidates: int
    same_year: bool


def cite_key(citation: str) -> tuple[int, str, int] | None:
    """("347 U. S. 483") and ("347 U.S. 483") both become (347, "US", 483)."""
    found = _CITE.match(citation)
    if not found:
        return None
    reporter = re.sub(r"[^A-Z0-9]", "", found[2].upper())
    return int(found[1]), reporter, int(found[3])


@cache
def name_words(name: str) -> tuple[frozenset[str], frozenset[str]]:
    """The distinctive words in a case name, and all of them."""
    words = frozenset(re.findall(r"[A-Z]{3,}", name.upper().replace("\u2019", "").replace("'", "")))
    return words - _COMMON, words


def same_name(a: str, b: str) -> bool:
    """Whether two case names share a party, allowing for a misspelling."""
    (strong_a, all_a), (strong_b, all_b) = name_words(a), name_words(b)
    if not strong_a or not strong_b:
        return bool(all_a) and all_a - {"THE"} == all_b - {"THE"}
    if strong_a & strong_b:
        return True
    return any(
        min(len(x), len(y)) >= 5 and SequenceMatcher(None, x, y).ratio() >= 0.8
        for x in strong_a
        for y in strong_b
    )


def _narrow(rows: list[Row], keep) -> list[Row]:
    """Apply a preference, but never let it remove every candidate."""
    return [r for r in rows if keep(r)] or rows


def match(decisions: Iterable[Decision], rows: Iterable[Row]) -> tuple[list[Match], list[Decision]]:
    """Return the matches and the decisions that have no trustworthy one."""
    by_citation: dict[tuple, dict[int, Row]] = defaultdict(dict)
    by_date: dict[date, list[Row]] = defaultdict(list)
    for row in rows:
        by_date[row.filed].append(row)
        for citation in row.citations:
            if key := cite_key(citation):
                by_citation[key][row.id] = row

    matches, missing = [], []
    for decision in decisions:
        cited: dict[int, Row] = {}
        for citation in (decision.us_cite, decision.sct_cite):
            if key := cite_key(citation):
                cited |= by_citation.get(key, {})
        named = [r for r in cited.values() if same_name(decision.name, r.name)]
        method, candidates = "", len(cited)
        if not named:
            days = (decision.decided + timedelta(n) for n in range(-_NEARBY, _NEARBY + 1))
            nearby = [r for day in days for r in by_date.get(day, [])]
            named = [r for r in nearby if same_name(decision.name, r.name)]
            method, candidates = "name_and_date", len(named)
        if not named:
            missing.append(decision)
            continue

        def same_year(row: Row, decided=decision.decided) -> bool:
            return abs(row.filed.year - decided.year) <= 1

        left = _narrow(_narrow(named, same_year), lambda r: r.cited_by > 0)
        best = max(left, key=lambda r: (r.text_length, -r.id))
        if not method:
            method = "only" if candidates == 1 else "rules" if len(left) == 1 else "longest"
        matches.append(Match(decision.scdb_id, best.id, method, candidates, same_year(best)))
    return matches, missing
