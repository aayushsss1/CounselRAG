"""Find the places where an opinion cites a Supreme Court decision.

This is the graph's own finder. The one that built the answer key (``evals/cites.py``) is
separate, so that the benchmark does not check the graph against itself.
"""

import re
from bisect import bisect_right
from dataclasses import dataclass, replace

from eyecite import get_citations
from eyecite.models import FullCaseCitation, IdCitation, ShortCaseCitation, SupraCitation

# Volumes 1 to 107 of the U.S. Reports also carry the reporters' own names and numbers.
# reporter: (U.S. volume just before its first one, number of volumes)
EARLY = {
    "Dall": (0, 4), "Cranch": (4, 9), "Wheat": (13, 12), "Pet": (25, 16), "How": (41, 24),
    "Black": (65, 2), "Wall": (67, 23), "Otto": (90, 17),
}  # fmt: skip
_LONG = {
    "Dallas": "Dall", "Cr": "Cranch", "Wheaton": "Wheat", "Peters": "Pet", "Howard": "How",
    "Wallace": "Wall",
}  # fmt: skip
_MODERN = {"US": "US", "SCT": "SCT", "LED": "LED", "LED2D": "LED2D"}

_BLANK = r"(?:[^\S\n]*\n){2,4}[^\S\n]*"
# A page can end inside a citation, which leaves a blank line in it: "505 U. S.", "144, 156".
_GAP = re.compile(
    rf"(?<=\d){_BLANK}(?=U\.\s?S\.\s*[\d_–—-])"
    rf"|(?:(?<=\d\sU\.S\.)|(?<=\d\sU\.\sS\.)){_BLANK}(?=\d{{1,4}}(?:,|\s\())"
    r"|[^\S\n]{2,}(?!\n)|[^\S\n]*(?<!\n)\n(?!\s*\n)\s*"
)
_DASHES = re.compile(r"(?<=[SCtd]\.)(\s*)([-–—]{2,})")
_YEAR = re.compile(r"[\s\d,\-–—_n.&*]{0,40}\((?:[A-Z][^()\d]{0,25})?(1[789]\d\d|20\d\d)\)")
_BARE_PAGE = re.compile(r"\s*,?\s*(\d{1,4})\b(?!\s+[A-Z][a-z]*\.)")
_ALONE = re.compile(r"\d+[^\S\n]*\n")
_LAST_OLD_STYLE = 300  # U.S. volume of 1937, when opinions had stopped writing "18 Id. 30"
_LIST = re.compile(r"(?:[\s\d,;.()&\-–]|and)*")
_UNKNOWN_BOOK = re.compile(r"\d{1,3}\s+[A-Z][\w.&'’ ]{1,40},?\s+\d{1,4}\b")
_ONLY_PIN = re.compile(r"[\s\d,\-–—_n.&*()=\[\]]*")
_NAMES = "|".join(sorted([*EARLY, *_LONG], key=len, reverse=True))
# Two forms the library does not know: "9 Wallace, 353" and, after it, "8 Id. 533".
_OURS = re.compile(
    rf"\b(?P<volume>\d{{1,3}})\s+(?:(?P<reporter>{_NAMES})\b\.?|(?P<same>[Ii]b(?:id)?\.|[Ii]d\.)),?"
    r"\s+(?P<page>\d{1,4})\b"
)
# "Alpha & Co. v. Beta," just before a citation. Words such as "See" may be caught as well.
_SMALL = r"of|the|and|for|ex|rel\.|et|al\.,?|in|de|la|&"
_VERSUS = re.compile(
    rf"((?:(?:[A-Z][\w.,'’&\-]*|{_SMALL})\s+){{1,12}})v(?:s|ersus)?\.?\s+((?:(?!\sv(?:s|ersus)?\.?\s)[^;:“”]){{2,140}}?)"
    r"[\s,(\[]*$"
)
_AFTER_NAME = re.compile(
    r"\s*(?:\((?:No|Nos|[A-Z][a-z]+ \d).*|,?\s*\b(?:supra|infra|ante|et al|in)\b.*|,\s*\d.*)$"
)
_CERT = re.compile(
    r"(?i)(?:\bcert(?:iorari|\.)|\bprobable jurisdiction|\bappeal dismissed|\brehearing)[^;]{0,60}$"
)


@dataclass(frozen=True)
class Mention:
    """One citation. ``page`` is where the decision starts, or for a short form the page meant."""

    start: int
    end: int
    form: str  # "full", "short", "supra", "id", or "other" for anything but this Court
    reporter: str = ""
    volume: int | None = None
    page: int | None = None  # empty for "576 U. S. ___"
    name: str = ""
    year: int | None = None
    parallel: bool = False  # repeats the decision just cited in another reporter
    order: bool = False  # "certiorari denied, 510 U. S. 832" cites an order, not a decision


def normal_key(volume: int, reporter: str, page: int | None) -> tuple[str, int, int | None] | None:
    """One form for all ways to write a citation, or nothing for other courts' reporters."""
    letters = re.sub(r"[^A-Za-z0-9]", "", reporter)
    if letters.upper() in _MODERN:
        return letters.upper(), volume, page
    early = _LONG.get(letters, letters)
    if early in EARLY and 1 <= volume <= EARLY[early][1]:
        return "US", EARLY[early][0] + volume, page
    return None


def find(text: str) -> list[Mention]:
    """All citations in order. Those of other courts are kept as "other", because "Id." after
    one of them does not mean a decision of this Court."""
    if not text.strip():
        return []
    stored = text
    text, places = _one_space(text)
    # The library knows "576 U. S. ___" but not "576 U. S. ----". The length stays the same.
    text = _DASHES.sub(lambda m: m[1] + "_" * len(m[2]), text)
    ours = [
        (*m.span(), m)
        for m in _OURS.finditer(text)
        if not (m["same"] and _is_footnote_number(stored, _back(m.start(), places)))
    ]
    spans = [(start, end) for start, end, _ in ours]
    theirs = [
        (*cite.span(), cite) for cite in get_citations(text) if not _overlaps(cite.span(), spans)
    ]
    found: list[Mention] = []
    for start, end, cite in sorted(ours + theirs, key=lambda x: x[:2]):
        whole = isinstance(cite, re.Match | FullCaseCitation)
        if whole and found and found[-1].form == "supra":
            if _ONLY_PIN.fullmatch(text[found[-1].end : start]):
                found.pop()  # "Alpha v. Beta, supra, 163 U. S. 537" is one citation
        gap = text[max(found[-1].end if found else 0, start - 300) : start]
        found.append(_mention(cite, text, start, end, gap, found))
    return [replace(m, start=_back(m.start, places), end=_back(m.end, places)) for m in found]


def _one_space(text: str) -> tuple[str, list[tuple[int, int]]]:
    """The library misses a citation with a line end or two spaces in it. Paragraphs stay apart.

    Also returns where characters were left out, to find the way back to the stored text.
    """
    parts, places, last, left_out = [], [(0, 0)], 0, 0
    for gap in _GAP.finditer(text):
        parts += [text[last : gap.start()], " "]
        last = gap.end()
        left_out += len(gap[0]) - 1
        places.append((gap.end() - left_out, left_out))
    return "".join(parts) + text[last:], places


def _is_footnote_number(stored: str, start: int) -> bool:
    """In "3", new line, "Id. 384." the 3 is the number of a note, not of a volume."""
    before = stored[:start].rpartition("\n")[2]
    return not before.strip() and bool(_ALONE.match(stored, start))


def _back(position: int, places: list[tuple[int, int]]) -> int:
    return position + places[bisect_right(places, (position, 1 << 60)) - 1][1]


def _same_list(gap: str, before: list[Mention]) -> bool:
    """ "Certiorari granted, 295 U. S. 726, 55 S. Ct. 833; 295 U. S. 727" cites two orders."""
    return bool(before) and before[-1].order and bool(_LIST.fullmatch(gap))


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    n = bisect_right(spans, (span[1], -1))
    return n > 0 and spans[n - 1][1] > span[0]


def _mention(cite, text: str, start: int, end: int, gap: str, before: list[Mention]) -> Mention:
    if isinstance(cite, re.Match | FullCaseCitation):
        key = _our_key(cite, gap, before) if isinstance(cite, re.Match) else _key(cite)
        if not key:
            return Mention(start, end, "other")
        year = _YEAR.match(text, end)
        beside = bool(before) and before[-1].form == "full" and bool(_ONLY_PIN.fullmatch(gap))
        parallel = beside and before[-1].reporter != key[0]
        return Mention(
            start, end, "full", *key,
            name=before[-1].name if parallel else _name(cite, gap),
            year=int(year[1]) if year else None,
            parallel=parallel,
            order=bool(_CERT.search(gap[-90:])) or _same_list(gap, before),
        )  # fmt: skip
    if isinstance(cite, ShortCaseCitation):
        key = _key(cite)
        if not key:
            return Mention(start, end, "other")
        return Mention(start, end, "short", *key, name=cite.metadata.antecedent_guess or "")
    if isinstance(cite, SupraCitation):
        short, full = cite.metadata.antecedent_guess or "", _name(cite, gap)
        # The library reads only "Graves" in "New York ex rel. Rogers v. Graves, supra".
        return Mention(start, end, "supra", name=full if short and short in full else short)
    if isinstance(cite, IdCitation):
        return _id(cite, text, start, end, gap, before)
    return Mention(start, end, "other")


def _key(cite) -> tuple[str, int, int | None] | None:
    volume, page = cite.groups.get("volume") or "", cite.groups.get("page") or ""
    if not volume.isdigit():
        return None
    return normal_key(int(volume), cite.corrected_reporter(), int(page) if page.isdigit() else None)


def _our_key(cite: re.Match, gap: str, before: list[Mention]) -> tuple[str, int, int | None] | None:
    volume, page = int(cite["volume"]), int(cite["page"])
    if cite["reporter"]:
        return normal_key(volume, cite["reporter"], page)
    if _UNKNOWN_BOOK.search(gap):
        return None  # "5 Id. 124" after a book that the library does not know
    last = _last_cited(before)  # "18 Id. 30": the reporter just cited, in another volume
    if not last or last.volume > _LAST_OLD_STYLE:
        return None  # "71 Ibid. 72 Post, at 12" has footnote numbers
    return last.reporter, _shift(volume, last), page


def _last_cited(before: list[Mention]) -> Mention | None:
    last = next((m for m in reversed(before) if m.form != "id"), None)
    return last if last and last.form == "full" else None


def _name(cite, gap: str) -> str:
    """The parties, if they stand between this citation and the last one."""
    found = _VERSUS.search(gap[-260:])
    # In "Alpha v. Beta, 8 Ohio, 524. Passenger Cases, 7 Howard, 447" the name is not for Howard.
    if found and not _UNKNOWN_BOOK.search(found[2]):
        first = re.sub(rf"^(?:(?:{_SMALL})\s+)+", "", found[1]).strip()
        return f"{first} v. {_AFTER_NAME.sub('', found[2])}"
    if not found and isinstance(cite, FullCaseCitation):
        sides = [cite.metadata.plaintiff, cite.metadata.defendant]
        if all(s and s[:12] in gap for s in sides):
            return " v. ".join(sides)
    one = re.search(r"\b((?:In re|Ex parte|Matter of|The) [A-Z][\w.'’\- ]{2,60}),?\s*\(?$", gap)
    return one[1] if one else ""


def _id(cite, text: str, start: int, end: int, gap: str, before: list[Mention]) -> Mention:
    """In old opinions "Id. 30" can be another decision, on page 30 of the same volume.
    "Id., at 30" is always a page of the decision just cited."""
    last = _last_cited(before)
    page = _BARE_PAGE.match(text, start + len(cite.matched_text()))
    # With other words in between and no case name, it can be a page of the trial record.
    if last and page and ((name := _name(cite, gap)) or _ONLY_PIN.fullmatch(gap)):
        return Mention(start, page.end(), "id", last.reporter, last.volume, int(page[1]), name)
    return Mention(start, end, "id")


def _shift(volume: int, last: Mention) -> int:
    """After "2 How. 497" (43 U.S.), "18 Id." means 18 How., which is 59 U.S."""
    if last.reporter == "US" and last.volume <= 107:
        for first, count in EARLY.values():
            if first < last.volume <= first + count and volume <= count:
                return first + volume
    return volume
