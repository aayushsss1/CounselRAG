"""Find passages that talk about overruling close to a citation of an earlier decision.

This is a plain word search used to choose and check labels. It is separate from the
extractor being tested, and a match alone never decides a label: someone reads the passage.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

NEAR = 300  # characters on each side of the citation
_CITE = re.compile(r"\b(\d{1,3})\s?U\.\s?S\.,?\s(?:\(?\d+ [A-Z][a-z]+\.?\)?,?\s)?(\d{1,4})\b")
_WORDS = re.compile(
    r"(?i)\b(?:overrul\w*|overturn\w*|disapprov\w*|repudiat\w*"
    r"|no longer (?:good law|controlling|the law|binding|viable|authoritative))\b"
)
_RULING = r"(?:motions?|demurrers?|objections?|exceptions?|pleas?|petitions?|assignments?)"
_NOT_PRECEDENT = re.compile(  # trial courts "overrule" motions and objections every day
    rf"(?i)overrul\w*\s+(?:\w+\W+){{0,4}}?{_RULING}\b|\b{_RULING}\b[^.;]{{0,60}}?\boverrul\w*"
)


@dataclass(frozen=True)
class Passage:
    cite: str
    start: int
    end: int
    word: str


def find(text: str, near: int = NEAR) -> Iterator[Passage]:
    """Every citation with overruling language nearby."""
    ruled_out = [m.span() for m in _NOT_PRECEDENT.finditer(text)]
    words = [m for m in _WORDS.finditer(text) if not any(a <= m.start() < b for a, b in ruled_out)]
    if not words:
        return
    for cited in _CITE.finditer(text):
        close = [
            w for w in words if w.end() > cited.start() - near and w.start() < cited.end() + near
        ]
        if close:
            nearest = min(close, key=lambda w: abs(w.start() - cited.start()))
            yield Passage(
                cite=f"{cited[1]} U.S. {cited[2]}",
                start=max(0, min(cited.start(), nearest.start()) - near),
                end=min(len(text), max(cited.end(), nearest.end()) + near),
                word=nearest.group().lower(),
            )
