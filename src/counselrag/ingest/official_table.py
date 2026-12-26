"""Read the official table of overruled decisions.

The table is part of the Constitution Annotated (2022), published by the Government Publishing
Office. It is used in two places: to make the benchmark's answers, and for the "Check a brief"
page. The code that builds the graph or answers questions may not import it. Nothing here prints
its entries, because most of them are answers in the benchmark's test part.
"""

import re
from dataclasses import dataclass
from io import BytesIO

URL = "https://www.govinfo.gov/content/pkg/GPO-CONAN-2022/pdf/GPO-CONAN-2022-42.pdf"
SHA256 = "3373a09b82ead2f557b46067dcf55368aa2238ce00f0901a536da923af1d2714"

_TITLE = re.compile(r"TABLE OF SUPREME COURT DECISIONS\s+OVERRULED BY SUBSEQUENT DECISION")
_NEXT_TITLE = re.compile(r"TABLE OF LAWS HELD UNCONSTITUTIONAL")
_HEADINGS = {
    "overruling",
    "overruled",
    "decision",
    "decision(s)",
    "year of",
    "year(s) of",
    "continues",
    "continued",
}
_CITE = re.compile(
    r"(?P<cite>\d+\s*U\.\s?S\.\s*(?:\([^)]*\)\s*)?\d+)[^()]{0,20}\((?P<year>\d{4})\)"
    r"|(?P<docket>Nos?\.\s+[\d\-–, ]+)\([^)]*?(?P<docket_year>\d{4})\)"
)
_NOTE = r"(?:\s*\([^)]*\))*"  # such as "(in part)" or "(re-argument)", after a citation
_LEFTOVER = re.compile(rf"\A{_NOTE}(?:\s*\d{{4}}\b)*\s*")  # the previous entry's note and year


@dataclass(frozen=True)
class Listed:
    """One decision as the table prints it, with a docket number if it had no page yet."""

    name: str
    cite: str
    year: int
    docket: str = ""
    in_part: bool = False


@dataclass(frozen=True)
class Row:
    overruling: Listed
    overruled: tuple[Listed, ...]


def read_pdf(content: bytes) -> list[str]:
    from pypdf import PdfReader  # only this step needs it

    return [page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages]


def find_table(pages: list[str]) -> list[str]:
    """The pages of the table itself, from its title to the title of the next table."""
    first = next(i for i, page in enumerate(pages) if _TITLE.search(page[:200]))
    last = next(i for i in range(first, len(pages)) if _NEXT_TITLE.search(pages[i][:200]))
    return pages[first:last]


def _body(page: str) -> str:
    """The entries on a page, without its title, column headings and page number."""
    lines = [line.strip() for line in page.split("\n") if line.strip()]
    if lines and lines[-1].isdigit():
        lines.pop()
    return "\n".join(line for line in lines if not _is_furniture(line))


def _is_furniture(line: str) -> bool:
    printed = re.search(
        r"SUPREME COURT DECISIONS|OVERRULED BY SUBSEQUENT|OVERRULED DECISIONS", line
    )
    return bool(printed) or line.lower() in _HEADINGS


def _plain_cite(printed: str) -> str:
    """ "75 U.S. (8 Wall.) 603" becomes "75 U.S. 603"."""
    volume, page = re.findall(r"\d+", re.sub(r"\([^)]*\)", " ", printed))
    return f"{volume} U.S. {page}"


def parse_table(pages: list[str]) -> list[Row]:
    """Turn the printed columns back into rows.

    After an overruling decision, its year and the next name share a line. After an
    overruled one, the year stands alone or is missing.
    """
    text = "\n".join(_body(page) for page in pages)
    found = list(_CITE.finditer(text))
    rows: list[tuple[Listed, list[Listed]]] = []
    end = 0
    for i, match in enumerate(found):
        name = _LEFTOVER.sub("", text[end : match.start()])
        following = text[match.end() : found[i + 1].start() if i + 1 < len(found) else None]
        listed = Listed(
            name=re.sub(r"\s+", " ", name).strip(" ,;"),
            cite=_plain_cite(match["cite"]) if match["cite"] else "",
            docket=" ".join(re.findall(r"\d+[-–]\d+", match["docket"] or "")).replace("–", "-"),
            year=int(match["year"] or match["docket_year"]),
            in_part="in part" in (name + re.match(_NOTE, following).group()).lower(),
        )
        if re.match(rf"{_NOTE}\s*{listed.year} [^\d\s]", following):
            rows.append((listed, []))
        else:
            rows[-1][1].append(listed)
        end = match.end()
    return [Row(overruling, tuple(overruled)) for overruling, overruled in rows]
