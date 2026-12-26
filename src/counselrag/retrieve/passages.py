"""Cut an opinion into passages of about 300 tokens.

A passage is a stretch of the stored opinion text, given by its start and end, so it can always
be checked against the opinion. Many texts have no blank lines and some have a line break after
every printed line, so a line break counts as the end of a paragraph only where a sentence ends.
"""

import re

PASSAGE_VERSION = 1  # raise it when the rules change, because every index depends on them

# In characters. These opinions have about 4.4 to a token.
SHORTEST, TARGET, LONGEST = 600, 1300, 2000

_CLOSERS = r"[\"”’')\]*]"
_STOP = re.compile(rf"[.?!]{_CLOSERS}*\d{{0,3}}(?=(?P<gap>\s+)[A-Z\d\"“‘'(\[§*])")
_LAST_WORD = re.compile(rf"([\w.]+|{_CLOSERS})$")
# "Mich." and "U. S." end in a full stop too, so a short word with a capital does not count.
_ENDS = re.compile(rf"[a-z.]+|\d+|[A-Z][a-z]{{5,}}|Court|State|Act|{_CLOSERS}")
_SHORT_FORMS = {
    "al", "art", "arts", "cert", "cf", "ch", "cl", "e.g", "ed", "etc", "i.e", "id", "ibid", "n",
    "nn", "no", "nos", "p", "par", "pp", "rel", "sec", "seq", "supp", "v", "vs", "viz", "vol",
}  # fmt: skip
_SPACE = re.compile(r"\s*")


def split(text: str) -> list[tuple[int, int]]:
    """Start and end of every passage, in order. Only the space between them is left out."""
    ends = _sentence_ends(text)
    passages = []
    start, stop = _SPACE.match(text).end(), len(text.rstrip())
    while stop - start > LONGEST:
        # Near the end, aim for two equal halves so that no scrap is left over.
        aim = start + min(TARGET, (stop - start) // 2)
        end = _cut(text, ends, start + SHORTEST, min(start + LONGEST, stop - SHORTEST), aim)
        passages.append((start, end))
        start = _SPACE.match(text, end).end()
    if stop > start:
        passages.append((start, stop))
    return passages


def _sentence_ends(text: str) -> list[tuple[int, bool]]:
    """Where sentences end, and whether a line ends there too, which makes it a paragraph."""
    ends = []
    for stop in _STOP.finditer(text):
        word = _LAST_WORD.search(text, max(0, stop.start() - 20), stop.start())
        if word and word[1] not in _SHORT_FORMS and _ENDS.fullmatch(word[1]):
            ends.append((stop.end(), "\n" in stop["gap"]))
    return ends


def _cut(text: str, ends: list[tuple[int, bool]], low: int, high: int, aim: int) -> int:
    """The best place between two limits: a paragraph, else a sentence, else a line or a space."""
    near = [(end, paragraph) for end, paragraph in ends if low <= end <= high]
    choices = [(not paragraph, abs(end - aim), end) for end, paragraph in near]
    if not choices:
        choices = [
            (text[place] != "\n", abs(place - aim), place)
            for place in range(low, high)
            if text[place].isspace() and not text[place - 1].isspace()
        ]
    return min(choices)[2] if choices else aim
