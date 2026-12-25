"""Decide which text belongs to which opinion.

A dissent is not the law, so it matters who is speaking. The dataset often stores a decision
as one block that mixes the reporter's summary, the lawyers' arguments, the Court's opinion
and the dissents. This module separates them where the text says clearly where each one starts,
and says "unknown" where it does not.
"""

import re
from dataclasses import dataclass, replace

TEXT_VERSION = 1  # change this whenever the cleaned text changes, because offsets depend on it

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


def clean(text: str) -> str:
    """Remove print artefacts that would break searching, and nothing else."""
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"\xad\s*", "", text)  # soft hyphens
    text = re.sub(r"(?<=[a-z])-\n[ \t]*(?=[a-z])", "", text)  # words split across lines
    text = re.sub(
        r"(?<!\S)\*\d{1,4}(?!\d)(?:[A-Z]\b)?[ \t]*", "", text
    )  # page markers such as *275
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _role(words: str) -> str:
    """Turn "concurring in part and dissenting in part" into an opinion type."""
    words = words.lower()
    concurs, dissents = "concurr" in words, "dissent" in words
    return MIXED if concurs and dissents else DISSENT if dissents else CONCURRENCE


# --- Slip opinions, about 2010 onwards: every page names the opinion it belongs to -------------

_PAGE_HEADER = re.compile(
    r"^(?:(?P<syllabus>Syllabus)|(?P<court>Opinion of the Court)|(?P<curiam>Per Curiam)"
    r"|Opinion of (?P<writer>[^\W\d_][\w’'\- ]*?), (?:C\. ?)?J\."
    r"|(?P<name>[A-Z][\w’'\-]*(?: [A-Z][\w’'\-]*)?), (?:C\. ?)?J\., "
    r"(?P<role>(?:concurring|dissenting)\b.*))$"
)
_RUNNING_TITLE = re.compile(
    r"^(?:\d+\s+.*[A-Z]{3,}.*|(?:\d+\s+)?Cite as: .*|.*\(Slip Opinion\).*)$"
)


def _split_pages(text: str) -> list[Opinion]:
    groups: list[tuple[str, str, list[str]]] = []
    for page in text.split("\f"):
        lines = page.split("\n")
        header, body_from, seen = None, 0, 0
        for number, line in enumerate(lines):
            line = re.sub(r"\s+", " ", line).strip()
            if not line:
                continue
            seen += 1
            if header := _PAGE_HEADER.match(line):
                body_from = number + 1
                break
            if seen == 1 and _RUNNING_TITLE.match(line):
                body_from = number + 1
            if seen >= 4:
                break
        if header is None:
            kind, author = groups[-1][:2] if groups else (UNKNOWN, "")
        elif header["syllabus"]:
            kind, author = "syllabus", ""
        elif header["court"]:
            kind, author = MAJORITY, ""
        elif header["curiam"]:
            kind, author = MAJORITY, "Per Curiam"
        elif header["writer"]:
            kind, author = "opinion_of", header["writer"]
        else:
            kind, author = _role(header["role"]), header["name"]
        body = "\n".join(lines[body_from:])
        if groups and groups[-1][:2] == (kind, author):
            groups[-1][2].append(body)
        else:
            groups.append((kind, author, [body]))

    roles = {author: kind for kind, author, _ in groups if kind in (CONCURRENCE, DISSENT, MIXED)}
    court_text = " ".join(body for kind, _, bodies in groups if kind == MAJORITY for body in bodies)
    merged: dict[tuple[str, str], list[str]] = {}
    for kind, author, bodies in groups:
        if kind == "syllabus":
            continue
        if kind == "opinion_of":
            kind = roles.get(author) or _role_of_writer(author, bodies[0], court_text)
        merged.setdefault((kind, author), []).extend(bodies)
    return [Opinion(k, a, "\n".join(b)) for (k, a), b in merged.items()]


def _role_of_writer(author: str, first_page: str, court_text: str) -> str:
    """Pages headed "Opinion of X" do not say what kind of opinion it is, but its opening does.

    It can be the part of the lead opinion that lacked a majority, or a separate opinion.
    """
    name = rf"JUSTICE\s+{re.escape(author)}"
    if opening := re.search(
        rf"(?i){name},[^.]{{0,300}}?\b(?:concurring|dissenting)\b[^.]*\.", first_page
    ):
        return _role(opening.group())
    if re.search(rf"(?i){name}\s+(?:announced|delivered)\s+the", court_text + first_page):
        return PLURALITY
    return UNKNOWN


# --- Older texts: each opinion opens with a line naming the justice ----------------------------

_JUSTICE = r"(?:mr\.\s+|mrs\.\s+|the\s+)?(?:chief\s+)?justice"
_COURT_SPEAKS = re.compile(
    rf"(?im)^\W*{_JUSTICE}\s+[^\n]{{2,160}}?\b(?:delivered|announced)\s+the\s+"
    r"(?:following\s+)?(?:opinion|judgment)"
)
_COURT_SPEAKS_OTHER = re.compile(
    r"(?m)^\W*(?:PER CURIAM\b|(?i:by the court)\b"
    r"|[A-Z][A-Za-z’'\-]+, (?:C(?:h|hief)?\. ?)?J(?:ustice)?\.?,?[^\n]{0,80}?delivered the opinion"
    r"|[A-Z][A-Z’'\-]+, (?:C\. ?)?J\.\s*$)"
)
_SEPARATE = re.compile(
    rf"(?im)^\W*{_JUSTICE}\s+(?P<name>[^\W\d_][\w’'\-]+)\b(?P<rest>[^\n]{{0,240}}?"
    r"\b(?:dissenting|concurring)\b[^\n]{0,90})$"
)
_NOTES = re.compile(r"(?m)^(?:NOTES|FOOTNOTES?|Notes|Footnotes):?$")
_FIRST_NOTE = re.compile(r"(?m)^\[1\]")
_DISSENT_NOTE = re.compile(
    r"(?i)\bjustices?\s+[^.\n]{2,200}?(?<!['\u2019]s )\bdissent(?:s|ed)?\b"
    r"|\bdissenting[:,]\s+(?:mr\.\s+)?(?:chief\s+)?justices?\b"
    r"|\bfor (?:dissenting )?opinion of [^\n]{2,200}?\b(?:ante|post)\b"
)
_NOTE_TAIL = 600  # more text than this after the note could be the dissent itself
_LATE = 0.8  # a "start" this far into the text is not the start of the Court's opinion


def _split_headings(text: str, trim: bool = True) -> list[Opinion]:
    """Divide a text at opening lines. ``trim`` drops what comes before the Court's own."""
    text = clean(text)  # headings are easier to find without page markers in front of them
    text, notes = _take_notes(text)
    limit = int(len(text) * _LATE)
    start = _COURT_SPEAKS.search(text, 0, limit) or _COURT_SPEAKS_OTHER.search(text, 0, limit)
    body = text[start.start() :] if start and trim else text
    cuts = [m for m in _SEPARATE.finditer(body) if _is_heading(m)]
    ends = [m.start() for m in cuts] + [len(body)]
    parts = [Opinion(MAJORITY, "", body[: ends[0]])]
    for cut, end in zip(cuts, ends[1:], strict=True):
        parts.append(Opinion(_role(cut["rest"]), cut["name"].title(), body[cut.start() : end]))
    return _return_notes(parts, notes)


def _take_notes(text: str) -> tuple[str, list[str]]:
    """Cut off a final NOTES section and divide it wherever the numbering starts again at 1."""
    headings = list(_NOTES.finditer(text))
    if not headings:
        return text, []
    section = text[headings[-1].end() :]
    starts = [m.start() for m in _FIRST_NOTE.finditer(section)]
    if not starts:
        return text[: headings[-1].start()], [section]
    ends = starts[1:] + [len(section)]
    sets = [section[i:j] for i, j in zip(starts, ends, strict=True)]
    sets[0] = section[: starts[0]] + sets[0]
    return text[: headings[-1].start()], sets


def _return_notes(parts: list[Opinion], notes: list[str]) -> list[Opinion]:
    """Give each set of notes back to its opinion, but only if the count leaves no doubt."""
    if not notes:
        return parts
    if len(parts) == 1:
        return [replace(parts[0], text=parts[0].text + "\n\n" + "\n".join(notes))]
    owners = [i for i, part in enumerate(parts) if "[1]" in part.text]
    if len(owners) != len(notes):
        return [*parts, Opinion(UNKNOWN, "Footnotes", "\n".join(notes))]
    parts = list(parts)
    for i, note in zip(owners, notes, strict=True):
        parts[i] = replace(parts[i], text=parts[i].text + "\n\n" + note)
    return parts


def _is_heading(found: re.Match) -> bool:
    """Reject sentences such as "Justice Stevens, dissenting in Roe, argued that ..."."""
    line = found.group().strip()
    return line[-1] in ".:]*" or line.lower().endswith(("dissenting", "concurring", "part"))


# --- Choosing between the sources ---------------------------------------------------------------


def choose_opinions(
    source: list[dict], dissent_votes: int | None = None, plurality: bool = False
) -> list[Opinion]:
    """Pick the best available division of a decision into opinions, cleaned and without repeats.

    ``source`` is the dataset's own list. In order of preference:

    1. A slip opinion, because every page names its author. The dataset's labels are less
       reliable here: for McGirt v. Oklahoma they put a dissent inside the Court's opinion.
    2. The dataset's separate opinions. The one labelled as the lead is still checked for
       other opinions inside it: for Ramos v. Louisiana it holds
       three concurrences and a dissent.
    3. One combined text, divided at the lines that open each opinion.
    """
    usable = [o for o in source if (o.get("opinion_text") or "").strip()]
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

    court = [o for o in opinions if o.type in (MAJORITY, UNKNOWN)]
    if dissent_votes and not any(o.type in (DISSENT, MIXED) for o in opinions):
        if not any(_only_notes_a_dissent(o.text) for o in court):
            # Someone dissented, but the text does not show where, so nobody is credited.
            opinions = [replace(o, type=UNSPLIT) if o in court else o for o in opinions]
    if plurality:
        opinions = [replace(o, type=PLURALITY) if o.type == MAJORITY else o for o in opinions]
    cleaned = (replace(o, author=o.author.strip().title(), text=clean(o.text)) for o in opinions)
    return [o for o in cleaned if o.text]


def _is_slip(text: str) -> bool:
    return "\f" in text and bool(re.search(r"\(Slip Opinion\)|Cite as: \d+ U\. ?S\.", text[:6000]))


def _split_labelled(parts: list[dict]) -> list[Opinion]:
    """Use the dataset's labels, moving any opinion found inside the lead to its own entry."""
    labelled = [
        Opinion(_SOURCE_TYPES[o["type"]], o.get("author_str") or "", o["opinion_text"])
        for o in parts
    ]
    known = {(o.type, o.author.lower()) for o in labelled}
    opinions = []
    for opinion in labelled:
        if opinion.type not in (MAJORITY, PLURALITY):
            opinions.append(opinion)
            continue
        first, *others = _split_headings(opinion.text, trim=False)
        opinions.append(replace(opinion, text=first.text))
        opinions += [o for o in others if (o.type, o.author.lower()) not in known]
    return opinions


def _only_notes_a_dissent(text: str) -> bool:
    """Whether the text ends by saying that a justice dissents, without giving the reasons."""
    body, _ = _take_notes(clean(text))
    return any(len(body) - m.end() <= _NOTE_TAIL for m in _DISSENT_NOTE.finditer(body))
