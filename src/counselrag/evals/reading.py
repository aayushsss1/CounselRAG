"""Prepare passages for people or models to read when the answer key is checked.

Overruled cases and controls are mixed, and nothing in an item says which it is.
"""

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache

from . import cites
from .language import _NOT_PRECEDENT, _WORDS, find

COURT = {"majority", "plurality", "combined_unsplit", "unknown"}
MAX_CHARS = 1300
_SOFTER = re.compile(  # wording that can signal an overruling without saying so
    r"(?i)\b(?:reject\w*|abandon\w*|discard\w*|disavow\w*|depart(?:ed|ure)?|reconsider\w*"
    r"|re-?examin\w*|erroneous\w*|wrongly|inconsistent|contrary|not (?:be )?follow\w*"
    r"|cannot (?:stand|be)|no longer|withdraw\w*|limited to|erosion|eroded|undermin\w*"
    r"|supersed\w*)\b"
)
COMMON = set(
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

    @property
    def telling(self) -> bool:
        """Whether it has any wording that could signal an overruling."""
        return bool(_WORDS.search(self.text) or _SOFTER.search(self.text))


@dataclass(frozen=True)
class _Marks:
    language: list  # passages with overruling language near a citation
    cited: dict[str, list[int]]
    words: list[tuple[int, int]]  # overruling words that are not about a motion


@cache
def _marks(text: str) -> _Marks:
    """What to look for in an opinion, kept because one opinion can concern many cases."""
    cited = defaultdict(list)
    for found in cites.find(text):
        cited[found.cite].append(found.start)
    ruled_out = [m.span() for m in _NOT_PRECEDENT.finditer(text)]
    words = [m.span() for m in _WORDS.finditer(text)]
    words = [w for w in words if not any(a <= w[0] < b for a, b in ruled_out)]
    return _Marks(list(find(text)), dict(cited), words)


def short_names(name: str) -> list[str]:
    """How later opinions refer to a case: usually by the first party that is not a common name."""
    found = []
    for side in re.split(r"\s+v\.?\s+", name, maxsplit=1):
        words = re.findall(r"[A-Z][\w’'\-]{2,}", side)
        own = [w for w in words if w.lower() not in COMMON]
        if own:
            found.append(own[0])
    return found


def excerpts(
    opinions: Iterable[Opinion], cite: str, name: str, limit: int, mentions: int
) -> list[Excerpt]:
    """The passages most likely to show whether these opinions overrule the case.

    Passages with overruling language come first, and the Court's own opinion before others.
    An opinion without one can still give up to ``mentions`` plain references.
    """
    found = []
    for opinion in opinions:
        text, marks = opinion.text, _marks(opinion.text)
        spans = [(p.start, p.end, 0) for p in marks.language if p.cite == cite]
        cited = marks.cited.get(cite, [])
        names = [re.escape(n) for n in short_names(name)]
        named = []
        if names and (marks.words or not cited or mentions > 1):
            named = [m.start() for m in re.finditer(rf"\b(?:{'|'.join(names)})\b", text)]
        if named and marks.words and (cited or len(names) == 1 or names_both(name, text)):
            for word_start, word_end in marks.words:
                close = named[
                    bisect_right(named, word_start - 250) : bisect_left(named, word_start + 250)
                ]
                if close:
                    at = min(word_start, close[0])
                    spans.append((max(0, at - 350), min(len(text), word_end + 450), 1))
        if not spans and mentions:
            # An opinion often cites a case once and then uses only its name, so when one opinion
            # is read closely, the names count as well.
            places = sorted({*cited, *named}) if mentions > 1 else list(cited or named)
            soft = [w.start() for w in _SOFTER.finditer(text)] if places else []
            places.sort(key=lambda at: min((abs(at - w) for w in soft), default=10**9))  # noqa: B023
            for at in places[:mentions]:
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


def names_both(name: str, text: str) -> bool:
    """Whether a text names a case by both parties, as in "Alpha Co. v. Beta"."""
    names = [re.escape(n) for n in short_names(name)]
    more = r"(?:(?:[A-Z&][\w.,&’'\-]*|of|the|for|and|ex|rel\.|de|la)\s+){0,6}?"  # rest of a name
    return len(names) == 2 and bool(
        re.search(rf"\b{names[0]}\b[^;\n]{{0,60}}?\bv\.\s+{more}{names[1]}\b", text)
    )


def names_near_language(text: str, near: int = 250) -> set[str]:
    """Capitalised words close to overruling language, to find cases named without a citation."""
    return {
        name
        for word in _WORDS.finditer(text)
        for name in re.findall(
            r"\b[A-Z][\w’'\-]{2,}", text[max(0, word.start() - near) : word.end() + near]
        )
    }


def strength(text: str, cite: str, name: str) -> int:
    """0 if a passage has overruling language near the citation, 1 near the name, or 2."""
    if any(passage.cite == cite for passage in find(text)):
        return 0
    names = "|".join(re.escape(n) for n in short_names(name))
    named = [m.start() for m in re.finditer(rf"\b(?:{names})\b", text)] if names else []
    words = [w.start() for w in _WORDS.finditer(text)]
    return 1 if any(abs(n - w) < 250 for n in named for w in words) else 2


def named_otherwise(text: str, cite: str, name: str) -> bool:
    """Whether a text cites the page but never uses the name. It may mean another case."""
    names = short_names(name) or [side for side in re.split(r"\s+v\.?\s+", name) if side]
    return bool(cites.places(text, cite)) and not any(
        re.search(rf"\b{re.escape(n)}\b", text) for n in names
    )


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
