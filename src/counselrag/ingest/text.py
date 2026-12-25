"""Decide which text belongs to which opinion.

A dissent is not the law, so it matters who is speaking. The dataset often stores a decision
as one block that mixes the reporter's summary, the lawyers' arguments, the Court's opinion
and the dissents. This module separates them where the text says clearly where each one starts,
and says "unknown" where it does not.
"""

import re
from dataclasses import dataclass, field, replace
from html import unescape

TEXT_VERSION = 2  # change this whenever the cleaned text changes, because offsets depend on it

MAJORITY = "majority"
PLURALITY = "plurality"
CONCURRENCE = "concurrence"
DISSENT = "dissent"
MIXED = "concur_dissent"
UNSPLIT = "combined_unsplit"
UNKNOWN = "unknown"

_SOURCE_TYPES = {
    "020lead": MAJORITY,
    "025plurality": PLURALITY,
    "030concurrence": CONCURRENCE,
    "035concurrenceinpart": MIXED,
    "040dissent": DISSENT,
}


@dataclass(frozen=True)
class Opinion:
    type: str
    author: str
    text: str


# Characters that the source stored in the wrong encoding, so they print as nothing. What each
# one stands for was checked in context: "\x9e" is a section sign in all seven opinions with it.
_BROKEN = {
    "\u0e42\x80\x94": "—",
    "\x97": "—",
    "\x86": "†",
    "\x87": "‡",
    "\x9c": "œ",
    "\x95": "•",
    "\x9e": "§",
    "&emdash;": "—",
}


def decode(text: str) -> str:
    """Turn web codes such as "&amp;" and broken characters into the ones that were meant.

    Real ampersands, as in "&c." and "AT&T", stay as they are.
    """
    text = re.sub(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[A-Za-z]+\d*);", lambda m: unescape(m[0]), text)
    for broken, meant in _BROKEN.items():
        text = text.replace(broken, meant)
    return text


def clean(text: str) -> str:
    """Remove print artefacts that would break searching, and nothing else."""
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"\xad\s*", "", text)  # soft hyphens
    text = re.sub(r"\b(well|self|quasi|cross)-\n[ \t]*(?=[a-z])", r"\1-", text)
    text = re.sub(r"(?<=[a-z])-\n[ \t]*(?=[a-z])", "", text)  # words split across lines
    text = _drop_page_marks(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _drop_page_marks(text: str) -> str:
    """Remove page markers such as *275.

    A marker is sometimes stuck to the number after it: "see *14415 U.S.C." is page 144 followed
    by "15 U.S.C.". Pages count up by one, so the markers around it show where to cut.
    """
    pattern = re.compile(r"(?<![^\s(\[\-])\*(?P<digits>\d{1,8})(?:[A-Z]\b)?(?P<after>[ \t]*)")
    known = {int(m["digits"]) for m in pattern.finditer(text) if len(m["digits"]) <= 4}

    def drop(found: re.Match) -> str:
        digits = found["digits"]
        alone = len(digits) <= 3 or (
            len(digits) == 4 and any(0 < abs(int(digits) - page) <= 50 for page in known)
        )
        if not alone:
            for size in range(min(4, len(digits) - 1), 1, -1):
                page = int(digits[:size])
                if digits[size] != "0" and known & {page - 1, page + 1}:
                    known.add(page)
                    return digits[size:] + found["after"]
        return "" if len(digits) <= 4 else found.group()

    return pattern.sub(drop, text)


def _role(words: str) -> str:
    """Turn "concurring in part and dissenting in part" into an opinion type."""
    words = words.lower()
    concurs, dissents = "concurr" in words, "dissent" in words
    return MIXED if concurs and dissents else DISSENT if dissents else CONCURRENCE


# --- Slip opinions, about 2010 onwards: every page names the opinion it belongs to -------------

_NAMES = r"[A-Z][\w’'\-]*(?:(?:,? and |, | )[A-Z][\w’'\-]*)*"
_PAGE_HEADER = re.compile(
    r"^(?:(?P<syllabus>Syllabus)|(?P<court>Opinion of the Court)|(?P<curiam>Per Curiam)"
    rf"|Opinion of (?P<writer>{_NAMES}) ?, (?:C\. ?)?JJ?\.,?"
    rf"|(?P<name>{_NAMES}) ?, (?:C\. ?)?JJ?\., (?P<role>(?:concurring|dissenting)\b.*))$"
)
_RUNNING_TITLE = re.compile(
    r"^(?:\d+\s+.*[A-Z]{3,}.*|(?:\d+\s+)?Cite as: .*|.*\(Slip Opinion\).*)$"
)
_CAPTION = "SUPREME COURT OF THE UNITED STATES"  # printed at the top of every new opinion
_OPENING = re.compile(
    r"(?P<curiam>PER CURIAM\.)"
    r"|(?P<who>(?:CHIEF )?JUSTICE [A-Z][^.]{0,500}?)\b(?P<act>delivered the opinion of the Court"
    r"|announced the judgment|concurring|dissenting|respecting)\b(?P<rest>[^.]{0,250})"
)
_SYLLABUS = "syllabus"


@dataclass
class _Section:
    type: str
    author: str
    pages: list[str] = field(default_factory=list)


def _split_pages(text: str) -> list[Opinion]:
    """Follow the page headers. The first page of each opinion also says who wrote it and how.

    Some headers are unreadable because two were printed on top of each other. Those pages
    belong to the opinion that was already open.
    """
    sections: list[_Section] = []
    roles: dict[str, str] = {}  # what each justice's separate opinion turned out to be
    leader = ""
    pages = text.split("\f")
    for page, following in zip(pages, [*pages[1:], ""], strict=True):
        header, top, body = _read_header(page)
        opening = _read_opening(page, following)
        current = sections[-1] if sections else _Section(_SYLLABUS, "")
        writer = header["writer"] or header["name"] if header else None
        # A large first letter is sometimes printed apart, which leaves "ENNEDY".
        writer = next((name for name in [leader, *roles] if writer and name[1:] == writer), writer)
        if (header and header["syllabus"]) or opening == _SYLLABUS:
            kind, author = _SYLLABUS, ""
        elif opening and opening["curiam"]:
            kind, author = MAJORITY, "Per Curiam"
        elif opening and opening["act"].startswith(("delivered", "announced")):
            author = leader = writer or _justice(opening["who"])
            alone = header["writer"] if header else opening["act"].startswith("announced")
            kind = PLURALITY if alone else MAJORITY
        elif opening:
            author = writer or _justice(opening["who"])
            kind = roles[author] = (
                UNKNOWN
                if opening["act"] == "respecting"
                else _role(opening["act"] + opening["rest"])
            )
        elif header and header["court"]:
            kind, author = MAJORITY, leader
        elif header and header["curiam"]:
            kind, author = MAJORITY, "Per Curiam"
        elif header and header["writer"]:
            kind, author = roles.get(writer, PLURALITY if writer == leader else UNKNOWN), writer
        elif header:
            kind, author = roles.get(writer, _role(header["role"])), writer
        elif _CAPTION in page:
            kind, author = UNKNOWN, ""
        elif current.type in (MAJORITY, PLURALITY) and _is_overprinted(top):
            kind, author = PLURALITY, leader
        elif current.type == _SYLLABUS and sections:
            kind, author = UNKNOWN, ""
        else:
            kind, author = current.type, current.author
        if (kind, author) != (current.type, current.author) or not sections:
            sections.append(_Section(kind, author))
        sections[-1].pages.append(body)

    merged: dict[tuple[str, str], list[str]] = {}
    for section in sections:
        if section.type != _SYLLABUS:
            merged.setdefault((section.type, section.author), []).extend(section.pages)
    return [Opinion(kind, author, "\n".join(pages)) for (kind, author), pages in merged.items()]


def _read_header(page: str) -> tuple[re.Match | None, str, str]:
    """Return the header, the text it was looked for in, and the page without its top lines."""
    lines = page.split("\n")
    body_from, top = 0, []
    for number, line in enumerate(lines):
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if header := _PAGE_HEADER.match(line):
            return header, "", "\n".join(lines[number + 1 :])
        if not top and _RUNNING_TITLE.match(line):
            body_from = number + 1
        top.append(line)
        if len(top) >= 4:
            break
    return None, " ".join(top), "\n".join(lines[body_from:])


def _read_opening(page: str, following: str) -> re.Match | str | None:
    """On the first page of an opinion, find the sentence that says who wrote it.

    After a very long list of parties, that sentence is on the following page.
    """
    if _CAPTION not in page:
        return None
    after = re.sub(r"\s+", " ", clean(page.split(_CAPTION, 1)[1]))
    if after.lstrip(" _").startswith("Syllabus"):
        return _SYLLABUS
    return _OPENING.search(after) or _OPENING.search(re.sub(r"\s+", " ", clean(following)))


def _is_overprinted(top: str) -> bool:
    """Whether "Opinion of X" was printed over "Opinion of the Court".

    That marks a part of the lead opinion that did not have a majority.
    """
    return "Opinion" in top and "Court" in top and "ppendix" not in top


def _justice(words: str) -> str:
    found = re.search(r"JUSTICE ([A-Z][A-Z’'\-]+)", words)
    return found[1] if found else ""


# --- Older texts: each opinion opens with a line naming the justice ----------------------------

# "Mr." is sometimes printed without its full stop, or misread as "Me." or "Mb."
_JUSTICE = r"(?:(?:m[a-z]{1,2}[.,]?|the)\s+)?(?:chief\s+)?justice"
_NAME = r"(?P<name>[^\W\d_][\w’'\-]+)"
_FOR_THE_COURT = r"\b(?:delivered|announced)\s+the\s+(?:following\s+)?(?:opinion|judgment)"
_COURT_SPEAKS = re.compile(
    rf"(?im)^\W*{_JUSTICE}\b[^\n]{{0,160}}?\n?[^\n]{{0,60}}?{_FOR_THE_COURT}"
)
_COURT_SPEAKS_OTHER = re.compile(
    r"(?m)^\W*(?:PER CURIAM\b|(?i:by the court)\b"
    r"|[A-Z][A-Za-z’'\-]+, (?:C(?:h|hief)?\. ?)?J(?:ustice)?\.?,?[^\n]{0,80}?delivered the opinion"
    r"|[A-Z][A-Z’'\-]+, (?:C\. ?)?J\.\s*$)"
)
# "JUSTICE STEVENS, with whom JUSTICE GINSBURG joins, dissenting." It can run over several
# lines, as long as none of them ends a sentence.
_SEPARATE = re.compile(
    rf"(?im)^\W*{_JUSTICE}\s+{_NAME}\b(?P<rest>"
    r"[^\n]{0,240}?\b(?:dissenting|concurring|assenting)\b[^\n]{0,90}"
    r"|,?\s*(?:(?:with\s+)?whom|joined\s+by|dissenting|concurring|assenting)\b"
    r"(?:[^\n]{0,160}(?<![.?!])\n){0,8}?"
    r"[^\n]{0,160}?\b(?:dissenting|concurring|assenting)\b[^\n]{0,90})$"
)
_JOINING = re.compile(r"(?i)(?:\bwhom|\bwith|\band|,)\s*$")  # the line before names the author
_OPINION_OF = re.compile(
    rf"(?im)^\W*(?:separate\s+)?opinion\s+of\s+{_JUSTICE}\s+{_NAME}\b"
    r"(?P<rest>[^\n]{0,240}(?:\n[^\n]{0,160}(?:dissenting|concurring|assenting)[^\n]{0,90})?)$"
)
# "Mr. Justice Marshall." on its own line, after the end of a sentence or a footnote number.
_NAME_ALONE = re.compile(
    r"(?m)(?:\A|(?<=\n\n)|(?<=[.”\"\]*]\n)|(?<=[.”\"]\d\n)|(?<=[.”\"]\d\d\n))\W*"
    rf"(?i:mr?s?[.,]? |m[a-z][.,]? )(?:Chief |CHIEF )?J(?:ustice|USTICE) {_NAME}[.:]?$"
    r"(?!\n[a-z])"  # not "Mr. Justice Butler / and I are of opinion"
)
_NAME_FIRST = re.compile(
    r"(?m)^(?P<name>[A-Z][a-zA-Z]+), (?:(?:Chief |Ch\. )?Justice|(?:C\. ?|Ch\. ?)?J)\.$"
)
_JUDGMENT = re.compile(r"(?i)\bso ordered\b|\b(?:affirm|revers|dismiss)")
_POSITIONS = r"(?i)took no part|not present|absent|\b(?:concur|dissent)s?\b"
_COUNSEL = re.compile(
    r"(?i)\b(?:for|contra)\b[^.]{0,60}\b(?:appell|plaintiff|defendant|petitioner|respondent|claimant"
    r"|united states|in error)|\bcontra\b|\bsubmitted\b|\bargued\b"
    r"|\bno (?:appearance|brief|counsel)\b"
)
_NOTES = re.compile(r"(?m)^(?:NOTES|FOOTNOTES?|Notes|Footnotes):?$")
_FIRST_NOTE = re.compile(r"(?m)^\[1\]")
_DISSENT_NOTE = re.compile(
    r"(?i)\bjustices?\s+[^.\n]{2,200}?(?<!['\u2019]s )\bdissent(?:s|ed)?\b"
    r"|\bdissenting[:,]\s+(?:mr\.\s+)?(?:chief\s+)?justices?\b"
    r"|\bfor (?:dissenting )?opinion of [^\n]{2,200}?\b(?:ante|post)\b"
)
_DISAGREES = re.compile(r"(?i)\bdissent|\b(?:cannot|unable to|not able to) (?:agree|concur|assent)")
_LOOSE_NOTES = "Footnotes"  # stands in for the author when the owner is unclear
_NOTE_TAIL = 600  # more text than this after the note could be the dissent itself
_LATE = 0.8  # a "start" this far into the text is not the start of the Court's opinion
_SHORT = 1500  # characters; less than this before a justice's name is a caption, not an opinion


def _split_headings(text: str, trim: bool = True) -> list[Opinion]:
    """Divide a text at opening lines. ``trim`` drops what comes before the Court's own."""
    text = clean(text)  # headings are easier to find without page markers in front of them
    text, notes = _take_notes(text)
    limit = int(len(text) * _LATE)
    # A labelled text that opens with a justice's name is that justice's, whoever comes later.
    has_author = not trim and re.match(rf"(?i)\W*{_JUSTICE}\s+{_NAME}", text)
    start = (
        _COURT_SPEAKS.search(text, 0, limit)
        or _COURT_SPEAKS_OTHER.search(text, 0, limit)
        or _NAME_ALONE.search(text)
        or _only_name(text)
    )
    if start and not re.search(r"(?i)deliver|announce|curiam|by the court", start.group()):
        labelled_late = not trim and start.start() > _SHORT
        second_name = has_author and start.start() > 0
        if labelled_late or second_name or _ends_with_judgment(text[: start.start()]):
            start = None  # a name alone, after a judgment, opens a separate opinion
    body = text[start.start() :] if start and trim else text
    cuts = _find_headings(body, start.group() if start else "")
    ends = [position for position, _, _ in cuts] + [len(body)]
    first = MAJORITY
    if not start and cuts and cuts[0][1] == UNKNOWN and (trim or ends[0] < _SHORT):
        if not has_author and not _ends_with_judgment(body[: ends[0]]):
            first = UNKNOWN  # early justices each gave an opinion, and this is only the caption
    parts = [Opinion(first, "", body[: ends[0]])]
    for (position, kind, author), end in zip(cuts, ends[1:], strict=True):
        parts.append(Opinion(kind, author, body[position:end]))
    return _return_notes([p for p in parts if p.text.strip()] or parts, notes)


def _ends_with_judgment(before: str) -> bool:
    """Whether a decision has just been announced, so that what follows is a separate opinion.

    A summary of the case also says that the court below "affirmed", but the lawyers' names
    come between that and the opinion.
    """
    lines = [line for line in before.split("\n") if line.strip()]
    while lines and re.search(_POSITIONS, lines[-1][-200:]):
        lines.pop()
    last = lines[-1][-200:] if lines else ""
    return bool(_JUDGMENT.search(last)) and not _COUNSEL.search(last)


def _only_name(text: str) -> re.Match | None:
    """ "MARSHALL, Ch. J." opens the Court's opinion, unless other justices are named that way.

    Before about 1801 each justice often gave an opinion, and none of them was the Court's.
    """
    found = list(_NAME_FIRST.finditer(text))
    return found[0] if len({m["name"].lower() for m in found}) == 1 else None


def _find_headings(body: str, start: str) -> list[tuple[int, str, str]]:
    """Where each separate opinion begins, with its type and author."""
    cuts = {}
    for found in [*_NAME_ALONE.finditer(body), *_NAME_FIRST.finditer(body)]:
        if found["name"].lower() not in start.lower() and body[: found.start()].strip():
            cuts[found.start()] = (UNKNOWN, found["name"])
    for found in _OPINION_OF.finditer(body):
        rest = found["rest"]
        if body[: found.start()].strip() and not re.search(r"\b(?:supra|ante|post|p\.)", rest):
            named = re.search(r"(?i)concurring|dissenting", rest)
            cuts[found.start()] = (_role(rest) if named else UNKNOWN, found["name"])
    for found in _SEPARATE.finditer(body):
        if not _is_heading(found) or _JOINING.search(body[: found.start()][-20:]):
            continue
        kind = _role(found["rest"])
        if re.search(rf"(?i){_FOR_THE_COURT}", found.group()):
            if not body[: found.start()].strip():
                continue  # the Court's own opening, which may add "concurring in part"
            kind = UNSPLIT  # one text that speaks partly for the Court and partly against it
        cuts[found.start()] = (kind, found["name"])
    return [(position, kind, author.title()) for position, (kind, author) in sorted(cuts.items())]


def _take_notes(text: str) -> tuple[str, list[str]]:
    """Cut off a final NOTES section and divide it wherever the numbering starts again at 1."""
    headings = list(_NOTES.finditer(text))
    if not headings:
        return text, []
    before, section = text[: headings[-1].start()], text[headings[-1].end() :]
    if late := next((m for m in _SEPARATE.finditer(section) if _is_heading(m)), None):
        before += section[late.start() :]  # an opinion printed after the notes
        section = section[: late.start()]
    starts = [m.start() for m in _FIRST_NOTE.finditer(section)]
    if not starts:
        return before, [section]
    ends = starts[1:] + [len(section)]
    sets = [section[i:j] for i, j in zip(starts, ends, strict=True)]
    sets[0] = section[: starts[0]] + sets[0]
    return before, sets


def _return_notes(parts: list[Opinion], notes: list[str]) -> list[Opinion]:
    """Give each set of notes back to its opinion, but only if the count leaves no doubt."""
    if not notes:
        return parts
    if len(parts) == 1:
        return [replace(parts[0], text=parts[0].text + "\n\n" + "\n".join(notes))]
    owners = [i for i, part in enumerate(parts) if "[1]" in part.text]
    if len(owners) != len(notes):
        return [*parts, Opinion(UNKNOWN, _LOOSE_NOTES, "\n".join(notes))]
    parts = list(parts)
    for i, note in zip(owners, notes, strict=True):
        parts[i] = replace(parts[i], text=parts[i].text + "\n\n" + note)
    return parts


def _is_heading(found: re.Match) -> bool:
    """Reject sentences such as "Justice Stevens, dissenting in Roe, argued that ..."."""
    line = found.group().strip()
    return line[-1] in ".:]*" or line.lower().endswith(
        ("dissenting", "concurring", "assenting", "part")
    )


# --- Choosing between the sources ---------------------------------------------------------------


def choose_opinions(
    source: list[dict], dissent_votes: int | None = None, plurality: bool = False
) -> list[Opinion]:
    """Pick the best available division of a decision into opinions, cleaned and without repeats.

    ``source`` is the dataset's own list. In order of preference:

    1. A slip opinion, because every page names its author. The dataset's labels are less
       reliable here: for McGirt v. Oklahoma they put a dissent inside the Court's opinion.
    2. The dataset's separate opinions. Each is still checked for others inside it: the text
       labelled as the lead of Ramos v. Louisiana holds three concurrences and a dissent.
    3. One combined text, divided at the lines that open each opinion.
    """
    source = [{**o, "opinion_text": decode(o.get("opinion_text") or "")} for o in source]
    usable = [o for o in source if o["opinion_text"].strip()]
    if not usable:
        return []
    parts = [o for o in usable if o["type"] in _SOURCE_TYPES]
    slip = next((o for o in usable if _is_slip(o["opinion_text"])), None)
    if slip:
        opinions = _split_pages(slip["opinion_text"])
    elif any(_SOURCE_TYPES[o["type"]] in (MAJORITY, PLURALITY) for o in parts):
        opinions = _split_labelled(parts)
    else:
        whole = max(usable, key=lambda o: (o["type"] == "010combined", len(o["opinion_text"])))
        opinions = _split_headings(whole["opinion_text"])

    court = [o for o in opinions if o.type == MAJORITY or (o.type == UNKNOWN and not o.author)]
    if dissent_votes and not any(_may_be_the_dissent(o) for o in opinions):
        if not any(_only_notes_a_dissent(o.text) for o in court):
            # Someone dissented, but the text does not show where, so nobody is credited.
            opinions = [replace(o, type=UNSPLIT) if o in court else o for o in opinions]
    if plurality and not slip:  # slip pages already say which parts had a majority
        opinions = [replace(o, type=PLURALITY) if o.type == MAJORITY else o for o in opinions]
    cleaned = (replace(o, author=o.author.strip().title(), text=clean(o.text)) for o in opinions)
    return [o for o in cleaned if o.text]


def _is_slip(text: str) -> bool:
    return "\f" in text and bool(re.search(r"\(Slip Opinion\)|Cite as: \d+ U\. ?S\.", text[:6000]))


def _split_labelled(parts: list[dict]) -> list[Opinion]:
    """Use the dataset's labels, giving any opinion found inside another its own entry."""
    labelled = [
        Opinion(_SOURCE_TYPES[o["type"]], o.get("author_str") or "", o["opinion_text"])
        for o in parts
    ]
    opinions = []
    for opinion in labelled:
        elsewhere = " ".join(_words(o.text) for o in labelled if o is not opinion)
        first, *others = _split_headings(opinion.text, trim=False)
        if first.type == MAJORITY or opinion.type not in (MAJORITY, PLURALITY):
            first = replace(opinion, text=first.text)  # the label is right about how it starts
        opinions.append(first)
        opinions += [o for o in others if not _is_repeated(o.text, elsewhere)]
    return opinions


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z]{2,}", clean(text).lower()))


def _is_repeated(text: str, elsewhere: str) -> bool:
    """Whether another entry already holds this text, judged by eight phrases spread over it."""
    words = _words(text).split()
    step = max(1, len(words) // 8)
    phrases = [" ".join(words[i : i + 8]) for i in range(0, len(words), step)]
    return sum(phrase in elsewhere for phrase in phrases) >= 0.75 * len(phrases)


def _may_be_the_dissent(opinion: Opinion) -> bool:
    if opinion.type == UNKNOWN and opinion.author not in ("", _LOOSE_NOTES):
        return bool(_DISAGREES.search(opinion.text))
    return opinion.type in (DISSENT, MIXED, UNSPLIT)


def _only_notes_a_dissent(text: str) -> bool:
    """Whether the text ends by saying that a justice dissents, without giving the reasons."""
    body, _ = _take_notes(clean(text))
    return any(len(body) - m.end() <= _NOTE_TAIL for m in _DISSENT_NOTE.finditer(body))


def says_i_dissent(text: str) -> bool:
    """A warning sign in a text that should be the Court's. It is not used to divide texts."""
    return bool(re.search(r"(?<![\"“'‘])\bI (?:\w+ ){0,3}dissent\b", text))
