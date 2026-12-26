"""Turn text into the words that keyword search compares.

People look for decisions by citation and by the names of the parties. Ordinary word splitting
turns "347 U. S. 483" into four common pieces. Here a citation is one word, however it is
written, and so are "N. L. R. B." and "O'Brien".
"""

import re
import unicodedata
from functools import cache

import Stemmer

from ..graph.cases import _AGENCIES, _AGENCY
from ..graph.citations import _NAMES, normal_key

# Raise it when the rules change, because the index depends on them. That includes the rules
# imported from ``graph``: nothing else notices when those change.
WORDS_VERSION = 2

# Left out because nearly every passage has them. "No", "not" and "over" can matter, so they stay.
_COMMON = set(
    "a an and are as at be been but by for from had has have he her his if in into is it its of on "
    "or such that the their them then there these they this to v vs was were which will with "
    "would".split()
)
_IN_NAMES = {
    "assn": "association", "bd": "board", "bros": "brothers", "co": "company", "comm": "commission",
    "commn": "commission", "commr": "commissioner", "corp": "corporation", "dept": "department",
    "govt": "government", "ins": "insurance", "intl": "international", "mfg": "manufacturing",
    "natl": "national", "rr": "railroad", "ry": "railway", "st": "saint",
}  # fmt: skip
# In names printed in capitals these are mostly "YELLOW CAB CO.", "LIFE INS. CO." and "SEC. 5".
_NOT_AGENCIES = {"CAB", "INS", "SEC"}
_CITATION = re.compile(
    rf"\b(?P<volume>\d{{1,3}})\s+(?P<reporter>U\.?\s?S\.?|S(?:up)?\.?\s?Ct\.?|L\.?\s?Ed\.?(?:\s?2d)?"
    rf"|(?:{_NAMES})\b\.?),?\s*(?:\(\d{{1,2}}\s+(?:{_NAMES})\b\.?\),?\s*)?"  # 5 U.S. (1 Cranch) 137
    r"(?:(?P<page>\b\d{1,4})\b|at\b|[_\-–—])",
    re.IGNORECASE,
)
_FULL = re.compile(r"\d+(?:us|sct|led|led2d)\d+")
_INITIALS = re.compile(r"\b(?:[A-Z]\.\s?){2,}|\b(?:[a-z]\.){2,}")
_WORD = re.compile(r"[a-z0-9]+")
_stemmer = Stemmer.Stemmer("english")


def words(text: str) -> list[str]:
    """The words of a passage or a question, in one form for all spellings."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = _CITATION.sub(_one_word, text)
    text = _INITIALS.sub(_join, text)
    text = _AGENCY.sub(_agency, text).lower()
    text = re.sub(r"\bco-(?=[a-z])", "co", re.sub(r"['’](?:s\b)?", "", text))
    return [_stem(word) for word in _WORD.findall(text) if word not in _COMMON]


def citations(text: str) -> set[str]:
    """Only the full citations of this Court's decisions, as ``words`` writes them."""
    return {word for word in words(text) if _FULL.fullmatch(word)}


def _one_word(found: re.Match) -> str:
    """Also gives the volume alone, because later mentions are often "347 U. S., at 495"."""
    reporter = re.sub(r"(?i)^sup", "S", found["reporter"]).capitalize()
    key = normal_key(int(found["volume"]), reporter, None)
    if not key:
        return found[0]
    volume = f" {key[1]}{key[0]}"
    return f"{volume}{found['page']}{volume} " if found["page"] else f"{volume} "


def _join(found: re.Match) -> str:
    letters = re.sub(r"[\s.]", "", found[0])
    return "United States " if letters.upper() == "US" else f"{letters} "


def _agency(found: re.Match) -> str:
    return found[0] if found[0] in _NOT_AGENCIES else _AGENCIES[found[0]]


@cache
def _stem(word: str) -> str:
    return _stemmer.stemWord(_IN_NAMES.get(word, word))
