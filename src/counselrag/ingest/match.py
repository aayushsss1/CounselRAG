"""Match each known Supreme Court decision to one row of the opinions dataset.

A citation is a volume and a page, and several short decisions can start on the same page. So a
shared citation is not enough. Both parties must agree, or one party and the date. A decision
without a trustworthy match is reported as missing, because wrong text would do more harm than
no text.
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from functools import cache

from .scdb import Decision

_CITE = re.compile(r"^\s*(\d+)\s+(\D+?(?:2d)?)\s+(\d+)\s*$")  # with "L. Ed. 2d"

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
    "TEXAS UTAH VERMONT VIRGINIA WASHINGTON WEST WISCONSIN WYOMING "
    "MANUFACTURING OIL GAS COAL IRON STEEL LAND WATER TRUST SAVINGS LIFE FIRE AMERICAN FEDERAL "
    "JOHN WILLIAM JAMES GEORGE CHARLES THOMAS HENRY JOSEPH ROBERT SAMUEL DAVID EDWARD BENJAMIN "
    "DANIEL PETER JACOB FRANCIS RICHARD ALEXANDER ANDREW FREDERICK ALBERT LOUIS WALTER".split()
)
# Words that say nothing about who the parties are.
_FILLER = set(
    "THE AND FOR ALS STATE STATES COMMONWEALTH AMERICA COMPANY CORPORATION CORP INC LTD PARTE REL "
    "MATTER COMPLAINANT PETITIONER APPELLANT PLAINTIFF DEFENDANT DEFENDANTS CLAIMANT INTERVENER "
    "INTERVENOR OTHERS ANOTHER".split()
)
_NEARBY = 31  # days. The two sources often disagree by a few weeks in early years.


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
    method: str  # "only", "rules" or "longest", from most to least certain
    candidates: int
    names: str  # "both" parties agree, or only "one"
    same_year: bool


def cite_key(citation: str) -> tuple[int, str, int] | None:
    """("347 U. S. 483") and ("347 U.S. 483") both become (347, "US", 483)."""
    found = _CITE.match(citation)
    if not found:
        return None
    reporter = re.sub(r"[^A-Z0-9]", "", found[2].upper())
    return int(found[1]), reporter, int(found[3])


def right_series(citations: Iterable[str], decided: date) -> list[str]:
    """The second series of the Lawyers' Edition began in October 1956. The source also names it
    for 910 older rows, which gave *Brown v. Board of Education* a citation from 1988."""
    if decided >= date(1956, 10, 1):
        return list(citations)
    return [re.sub(r"L\. ?Ed\. ?2d", "L. Ed.", x) for x in citations]


@cache
def _words(party: str) -> tuple[frozenset[str], frozenset[str]]:
    """The distinctive words in a party's name, and the common ones."""
    name = unicodedata.normalize("NFKD", party.upper()).encode("ascii", "ignore").decode()
    name = re.sub(r"(?<=S)'(?=[A-Z]{3})", " ", name)  # "FARMERS'LOAN"
    name = name.replace("'", "")
    name = re.sub(r"\b([A-Z])\.\s*(?=[A-Z]\b)", r"\1", name)  # "M. L. B." becomes "MLB."
    words = frozenset(re.findall(r"[A-Z]{3,}", name)) - _FILLER
    return words - _COMMON, words & _COMMON


def _same_party(a: str, b: str) -> str:
    """How well two names of one party agree: "yes", "similar" (a misspelling) or "no"."""
    (strong_a, weak_a), (strong_b, weak_b) = _words(a), _words(b)
    if strong_a & strong_b:
        return "yes"
    if not strong_a or not strong_b:
        # "Washington" is a common word here, so all of the shorter name has to be in the other.
        shared = weak_a & weak_b
        return "yes" if shared and shared in (weak_a, weak_b) else "no"
    similar = any(
        min(len(x), len(y)) >= 4 and SequenceMatcher(None, x, y).ratio() >= 0.8
        for x in strong_a
        for y in strong_b
    )
    return "similar" if similar else "no"


def same_name(a: str, b: str) -> str:
    """Compare two case names: "both" parties agree, only "one" does, or "none"."""
    a, b = (n.replace("\u2019", "'") for n in (a, b))
    sides_a, sides_b = (re.split(r"\s+V(?:S|ERSUS)?\.?\s+", n.upper(), maxsplit=1) for n in (a, b))
    if len(sides_a) != len(sides_b):  # "The Schooner Peggy" against "United States v. Peggy"
        return "one" if _same_party(a, b) == "yes" else "none"
    agree = [_same_party(x, y) for x, y in zip(sides_a, sides_b, strict=True)]
    if "no" not in agree:
        return "both"
    if len(agree) == 2 and _same_party(sides_a[0], sides_b[1]) == "yes":
        if _same_party(sides_a[1], sides_b[0]) == "yes":
            return "both"  # one source names the parties the other way round
    return "one" if "yes" in agree else "none"


def _narrow(rows: list[Row], keep) -> list[Row]:
    """Apply a preference, but never let it remove every candidate."""
    return [r for r in rows if keep(r)] or rows


def match(decisions: Iterable[Decision], rows: Iterable[Row]) -> tuple[list[Match], list[Decision]]:
    """Return the matches and the decisions that have no trustworthy one."""
    decisions = list(decisions)
    by_citation: dict[tuple, dict[int, Row]] = defaultdict(dict)
    for row in rows:
        for citation in row.citations:
            if row.text_length and (key := cite_key(citation)):
                by_citation[key][row.id] = row

    found = [(d, result) for d in decisions if (result := _best_row(d, by_citation))]
    claims = defaultdict(list)
    for decision, result in found:
        claims[result.row_id].append((decision, result))
    refused = {d.scdb_id for rivals in claims.values() for d in _weaker(rivals)}
    matches = [result for decision, result in found if decision.scdb_id not in refused]
    matched = {m.scdb_id for m in matches}
    return matches, [d for d in decisions if d.scdb_id not in matched]


def _best_row(decision: Decision, by_citation: dict) -> Match | None:
    cited: dict[int, Row] = {}
    for citation in (decision.us_cite, decision.sct_cite):
        if key := cite_key(citation):
            cited |= by_citation.get(key, {})

    def days_apart(row: Row) -> int:
        return abs((row.filed - decision.decided).days)

    agreed = {r.id: same_name(decision.name, r.name) for r in cited.values()}
    left = [r for r in cited.values() if agreed[r.id] == "both"] or [
        r for r in cited.values() if agreed[r.id] == "one" and days_apart(r) <= _NEARBY
    ]
    if not left:
        return None
    left = _narrow(left, lambda r: days_apart(r) <= 366)
    longest = max(r.text_length for r in left)
    left = _narrow(left, lambda r: r.cited_by > 0 and 3 * r.text_length >= longest)
    best = max(left, key=lambda r: (r.text_length, -r.id))
    method = "only" if len(cited) == 1 else "rules" if len(left) == 1 else "longest"
    return Match(
        decision.scdb_id, best.id, method, len(cited), agreed[best.id], days_apart(best) <= 366
    )


def _weaker(rivals: list[tuple[Decision, Match]]) -> list[Decision]:
    """When several decisions claim one row, find those with the weaker claim.

    Two can both be right, because the Court sometimes decides two cases in one opinion.
    """
    if len(rivals) == 1 or all(m.names == "one" for _, m in rivals):
        return []
    return [d for d, m in rivals if m.names == "one"]
