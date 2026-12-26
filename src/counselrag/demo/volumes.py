"""U.S. citations for decisions since 2014, which COLD Cases does not have.

Volumes 575 to 591 come from CourtListener's citation table, whose decisions have the same
numbers as the rows of COLD Cases. Volumes 573 and 574 are missing there, so they come from the
tables of cases in the Court's own bound volumes.
"""

import bz2
import csv
import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from ..ingest.match import same_name

_SITE = "https://www.supremecourt.gov/opinions/boundvolumes/"
CITATIONS = (
    "https://com-courtlistener-storage.s3-us-west-2.amazonaws.com/bulk-data/"
    "citations-2026-09-30.csv.bz2",
    "f8ab2a9a8722733c5573ce7ef8e3863a32b66a5e8a1dabdf38d8c9180cc8b75d",
)
# A bound volume, its checksum, when its decisions were made, and the page where its orders start.
VOLUMES = {
    573: (f"{_SITE}573BV.pdf", "bea4f097f25159f056163977e225e0587db669f333d91ce4ec7fb09f43ccd8b4",
          date(2014, 6, 1), date(2014, 9, 30), 901),
    574: (f"{_SITE}574BV.pdf", "32146f01f013a06ea8c21348ae8aa0bcb95c8d1ddca77d3fb819824172460507",
          date(2014, 10, 1), date(2015, 3, 31), 801),
}  # fmt: skip
# Decisions that CourtListener's table lacks, or that are hard to match by name. The first six are
# from the Court's bound volumes, and the others from its own list for the 2019 term:
# https://www.supremecourt.gov/opinions/slipopinion/19
LISTED = (
    ("Kansas v. Nebraska", date(2015, 2, 24), "574 U.S. 445"),
    ("North Carolina State Bd. of Dental Examiners v. FTC", date(2015, 2, 25), "574 U.S. 494"),
    ("Direct Marketing Assn. v. Brohl", date(2015, 3, 3), "575 U.S. 1"),
    ("Duncan v. Owens", date(2016, 1, 20), "577 U.S. 189"),
    ("Duncan v. Owens", date(2016, 1, 20), "136 S. Ct. 651"),  # too short to pass for a decision
    ("James v. City of Boise", date(2016, 1, 25), "577 U.S. 306"),
    ("Montana v. Wyoming", date(2016, 3, 21), "577 U.S. 423"),
    ("Maine Community Health Options v. United States", date(2020, 4, 27), "590 U.S. 296"),
    ("United States Forest Service v. Cowpasture River Preservation Assn.", date(2020, 6, 15),
     "590 U.S. 604"),
    ("Department of Homeland Security v. Regents of the University of California",
     date(2020, 6, 18), "591 U.S. 1"),
    ("June Medical Services L. L. C. v. Russo", date(2020, 6, 29), "591 U.S. 299"),
    ("Little Sisters of the Poor Saints Peter and Paul Home v. Pennsylvania", date(2020, 7, 8),
     "591 U.S. 657"),
    ("Our Lady of Guadalupe School v. Morrissey-Berru", date(2020, 7, 8), "591 U.S. 732"),
    ("Colorado Dept. of State v. Baca", date(2020, 7, 6), "140 S. Ct. 2316"),
    ("Trump v. Mazars USA, LLP", date(2020, 7, 9), "591 U.S. 848"),
    ("McGirt v. Oklahoma", date(2020, 7, 9), "591 U.S. 894"),
    ("Sharp v. Murphy", date(2020, 7, 9), "591 U.S. 977"),
)  # fmt: skip
FIRST = 573
ORDERS = 800  # In these volumes the orders start on page 801, 901 or later.
_ENTRY = re.compile(r"(?P<name>.+?)[ .]*(?<![\w-])(?P<pages>\d{1,4}(?:, ?\d{1,4})*)")


def courtlistener(file: Path, wanted: set[int]) -> dict[int, list[str]]:
    """The U.S. citations of some decisions, from volume 573 on."""
    found: dict[int, list[str]] = {}
    with bz2.open(file, "rt", encoding="utf-8") as stream:
        lines = (line for line in stream if ',"U.S.",' in line)  # one in ten, and much faster
        for _, volume, _, page, _, case, *_ in csv.reader(lines):
            if volume.isdigit() and page.isdigit() and int(volume) >= FIRST and int(case) in wanted:
                found.setdefault(int(case), []).append(f"{volume} U.S. {page}")
    return found


def table_of_cases(pages: Iterable[str]) -> list[tuple[str, int]]:
    """Every name and page in the front of a volume. "Abbott; Nixon v." is "Nixon v. Abbott"."""
    found = set()
    for page in pages:
        if "TABLE OF CASES REPORTED" not in page:
            continue
        name = ""
        for line in re.split(r"TABLE OF CASES REPORTED\s*(?:[ivxl]+\s+)?(?:Page\b)?", page)[
            1
        ].split("\n"):
            name = f"{name} {line}".strip() if name else line.strip()
            if not (m := _ENTRY.fullmatch(name)):
                # A long name goes on in the next line. Notes and headings end in a full stop.
                name = name if re.search(r"\w$|,$|&$|v\.$", name) and len(name) < 120 else ""
                continue
            plain, name = re.sub(r"(?: \.)+$", "", m["name"]).strip(), ""
            if turned := re.fullmatch(r"(.+); (.+) v", plain):  # the pattern took the full stop
                plain = f"{turned[2]} v. {turned[1]}"
            found |= {(plain, int(x)) for x in re.findall(r"\d+", m["pages"])}
    return sorted(found, key=lambda x: (x[1], x[0]))


def _plain(name: str) -> str:
    """The PDF loses letters that are printed as one, as in "Executive Benefts". The source writes
    "M&G Polymers United States, LLC" for "M&G Polymers USA, LLC"."""
    name = re.sub(r"\bUnited States(?=,? (?:LLC|Inc\.|Corp\.))", "USA", name)
    return re.sub(r"f(?:f?[il]|f)", "f", name)


def decisions_in(table: Iterable[tuple[str, int]], volume: int) -> list[tuple[str, date, str]]:
    """The decisions in a table of cases, without the orders. The table has no dates."""
    _, _, first, _, orders = VOLUMES[volume]
    names = {page: name for name, page in reversed(list(table)) if page < orders}
    return [(name, first, f"{volume} U.S. {page}") for page, name in sorted(names.items())]


def merge(decisions: list[tuple], more: Iterable[tuple[str, date, str]]) -> list[tuple]:
    """One entry for each recent decision, with all its citations.

    The source has many decisions since 2014 twice, once with each kind of citation. ``more`` has
    decisions with a U.S. citation, and a date that is exact or the first day of a volume. If the
    source does not have such a decision, only the year is kept."""
    windows = {first: last for _, _, first, last, _ in VOLUMES.values()}
    old = [x for x in decisions if x[1] < min(windows)]
    recent = [[name, day, set(cites)] for name, day, cites in decisions if day >= min(windows)]

    def same(name: str, first: date, last: date, how: str) -> list[list]:
        plain = _plain(name)
        return [
            x
            for x in recent
            if isinstance(x[1], date)
            and first <= x[1] <= last
            and same_name(plain, _plain(x[0])) == how
        ]

    known = {cite for x in recent for cite in x[2]}
    for name, day, cite in more:
        if cite in known and _pages([cite]):  # two decisions can share a page of the S. Ct.
            continue
        known.add(cite)
        last = windows.get(day, day)
        found = same(name, day, last, "both")
        if not found and "United States" not in name:  # "Riley v. Cal. United States"
            one = same(name, day, last, "one")
            found = one if len({x[1] for x in one}) == 1 else []
        if found and len({x[1] for x in found}) == 1:
            found[0][2].add(cite)
            if "United States" in found[0][0] and "United States" not in name:
                found[0][0] = name
        else:
            recent.append([name, day.year if day in windows else day, {cite}])
    # Now entries of one day with one name are one decision, unless their citations disagree.
    kept: list[list] = []
    for entry in sorted(recent, key=lambda x: not _pages(x[2])):
        twins = [
            x for x in kept
            if x[1] == entry[1] and same_name(_plain(x[0]), _plain(entry[0])) == "both"
            and (not _pages(entry[2]) or _pages(entry[2]) & _pages(x[2]))
        ]  # fmt: skip
        if twins:
            twins[0][2] |= entry[2]
        else:
            kept.append(entry)
    return old + [(name, day, sorted(cites)) for name, day, cites in kept]


def _pages(citations: Iterable[str]) -> set[str]:
    """Without "2014 U.S. LEXIS 3991", which is a number in a database."""
    return {x for x in citations if re.fullmatch(r"\d+ U\.S\. \d+", x)}
