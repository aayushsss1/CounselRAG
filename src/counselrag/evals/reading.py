"""Prepare passages for people or models to read when the answer key is checked.

Overruled cases and controls are mixed, and nothing in an item says which it is.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .language import _NOT_PRECEDENT, _WORDS, find

COURT = {"majority", "plurality", "combined_unsplit", "unknown"}
MAX_CHARS = 1300
_SOFTER = re.compile(  # wording that can signal an overruling without saying so
    r"(?i)\b(?:reject\w*|abandon\w*|discard\w*|disavow\w*|depart(?:ed|ure)?|reconsider\w*"
    r"|re-?examin\w*|erroneous\w*|wrongly|inconsistent|contrary|not (?:be )?follow\w*"
    r"|cannot (?:stand|be)|no longer|withdraw\w*|limited to|erosion|eroded|undermin\w*"
    r"|supersed\w*)\b"
)
_COMMON = set(
    "united states state commonwealth city county town village board commission commissioner "
    "secretary department railroad railway company corp corporation inc bank national american "
    "insurance association international union the and for new north south east west first "
    "director attorney general people school district federal trade labor relations internal "
    "revenue ex parte matter estate life mutual pacific central western southern northern "
    "alabama alaska arizona arkansas california colorado connecticut delaware florida georgia "
    "hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland massachusetts "
    "michigan minnesota mississippi missouri montana nebraska nevada hampshire jersey mexico york "
    "carolina dakota ohio oklahoma oregon pennsylvania rhode island tennessee texas utah vermont "
    "virginia washington wisconsin wyoming columbia chicago boston".split()
)


@dataclass(frozen=True)
class Opinion:
    case_id: str
    kind: str
    text: str


@dataclass(frozen=True)
class Excerpt:
    later_case: str
    opinion: str
    text: str


def short_names(name: str) -> list[str]:
    """How later opinions refer to a case: usually by the first party that is not a common name."""
    found = []
    for side in re.split(r"\s+v\.?\s+", name, maxsplit=1):
        words = re.findall(r"[A-Z][\w’'\-]{2,}", side)
        own = [w for w in words if w.lower() not in _COMMON]
        if own:
            found.append(own[0])
    return found


def excerpts(
    opinions: Iterable[Opinion], cite: str, name: str, limit: int, mentions: bool
) -> list[Excerpt]:
    """The passages most likely to show whether these opinions overrule the case.

    Passages with overruling language come first, and the Court's own opinion before others.
    With ``mentions``, plain references are used if there is no such passage.
    """
    found = []
    for opinion in opinions:
        text = opinion.text
        spans = [(p.start, p.end, 0) for p in find(text) if p.cite == cite]
        names = [re.escape(n) for n in short_names(name)]
        named = list(re.finditer(rf"\b(?:{'|'.join(names)})\b", text)) if names else []
        ruled_out = [m.span() for m in _NOT_PRECEDENT.finditer(text)]
        for word in _WORDS.finditer(text):
            if any(a <= word.start() < b for a, b in ruled_out):
                continue
            close = [m for m in named if abs(m.start() - word.start()) < 250]
            if close and (cite_in(text, cite) or len(names) == 1):
                at = min([word.start(), *(m.start() for m in close)])
                spans.append((max(0, at - 350), min(len(text), word.end() + 450), 1))
        if not spans and mentions:
            cited = [m.start() for m in re.finditer(cite_pattern(cite), text)]
            places = cited or [m.start() for m in named]
            soft = [w.start() for w in _SOFTER.finditer(text)] if places else []
            places.sort(key=lambda at: min((abs(at - w) for w in soft), default=10**9))  # noqa: B023
            for at in places[:3]:
                spans.append((max(0, at - 500), min(len(text), at + 700), 2))
        for start, end, rank in merge(spans):
            found.append((rank, opinion.kind not in COURT, len(found), opinion, start, end))
    found.sort(key=lambda f: f[:3])
    court = next((f for f in found if not f[1]), None)
    if court in found[limit:]:  # always show what the Court itself said, if it said anything
        found.insert(limit - 1, court)
    return [
        Excerpt(o.case_id, o.kind, clip(o.text, start, end))
        for _, _, _, o, start, end in found[:limit]
    ]


def cite_pattern(cite: str) -> str:
    volume, page = re.findall(r"\d+", cite)
    return rf"\b{volume}\s?U\.\s?S\.,?\s(?:\(?\d+ [A-Z][a-z]+\.?\)?,?\s)?{page}\b"


def cite_in(text: str, cite: str) -> bool:
    return bool(re.search(cite_pattern(cite), text))


def named_otherwise(text: str, cite: str, name: str) -> bool:
    """Whether a text cites the page but never uses the name. It may mean another case."""
    names = short_names(name) or [side for side in re.split(r"\s+v\.?\s+", name) if side]
    return cite_in(text, cite) and not any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)


def merge(spans: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Join overlapping passages, unless the result would be too long to read."""
    merged: list[tuple[int, int, int]] = []
    for start, end, rank in sorted(spans):
        if merged and start < merged[-1][1]:
            a, b, r = merged[-1]
            if max(b, end) - a <= MAX_CHARS:
                merged[-1] = (a, max(b, end), min(r, rank))
                continue
            if end <= b + 200:
                continue
        merged.append((start, end, rank))
    return merged


def clip(text: str, start: int, end: int) -> str:
    """Cut at spaces, so that a quotation from the excerpt can be found in the source."""
    end = min(end, start + MAX_CHARS)
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return text[start:end].strip()


def widen(text: str, excerpt: str, extra: int) -> str:
    """The same passage with more of the opinion on each side, cut at paragraph ends."""
    at = text.index(excerpt)
    start, end = max(0, at - extra), min(len(text), at + len(excerpt) + extra)
    if start and 0 <= (cut := text.find("\n", start, at)):
        start = cut + 1
    if end < len(text) and (cut := text.rfind("\n", at + len(excerpt), end)) > 0:
        end = cut
    return text[start:end].strip()
