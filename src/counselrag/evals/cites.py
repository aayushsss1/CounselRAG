"""Recognise citations of the Court's decisions, including the old reporter names.

Volumes 1 to 90 of the U.S. Reports were first published under the names of the reporters,
and later opinions often cite only those: "8 Wall. 603" is 75 U.S. 603.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

# reporter: (number of volumes, U.S. volume just before its first one, how it is written)
_REPORTERS = {
    "Dallas": (4, 0, r"Dall(?:as)?"),
    "Cranch": (9, 4, r"Cr(?:anch)?"),
    "Wheaton": (12, 13, r"Wheat(?:on)?"),
    "Peters": (16, 25, r"Pet(?:ers)?"),
    "Howard": (24, 41, r"How(?:ard)?"),
    "Black": (2, 65, r"Black"),
    "Wallace": (23, 67, r"Wall(?:ace)?"),
    "Otto": (17, 90, r"Otto"),
}
_OLD_NAME = "|".join(f"(?P<{name}>{written})" for name, (_, _, written) in _REPORTERS.items())
_CITE = re.compile(
    r"\b(?P<volume>\d{1,3})\s?(?:"
    r"U\.\s?S\.,?\s(?:\(?\d+ [A-Z][a-z]+\.?\)?,?\s)?(?P<page>\d{1,4})"
    rf"|(?:{_OLD_NAME})\.?,?\s(?:\(?U\.\s?S\.\)?,?\s)?(?P<old_page>\d{{1,4}}))\b"
)


@dataclass(frozen=True)
class Cite:
    cite: str  # always in the modern form, such as "75 U.S. 603"
    start: int
    end: int


def find(text: str) -> Iterator[Cite]:
    for match in _CITE.finditer(text):
        volume = int(match["volume"])
        if match["page"]:
            yield Cite(f"{volume} U.S. {int(match['page'])}", *match.span())
            continue
        name = next(name for name in _REPORTERS if match[name])
        volumes, before, _ = _REPORTERS[name]
        if 1 <= volume <= volumes:
            yield Cite(f"{before + volume} U.S. {int(match['old_page'])}", *match.span())


def places(text: str, cite: str) -> list[int]:
    """Where a text cites one decision, in either form."""
    return [found.start for found in find(text) if found.cite == cite]
