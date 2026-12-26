"""Write the data for the "Check a brief" page: ``python -m counselrag.demo.build``.

The page runs in the visitor's browser, so it gets three small text files. Names, dates and
citations come from COLD Cases, which is in the public domain. Nothing here comes from SCDB, whose
terms are non-commercial, or from the overruling links that this project extracts.
"""

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import duckdb

from ..ingest import official_table
from ..ingest.fetch import download
from ..ingest.match import same_name
from ..ingest.official_table import Row, read_pdf
from ..ingest.sources import CUTOFF
from . import volumes

LONG = 3000  # characters. An uncited row this long is a decision, and a shorter one an order.
LAST_VOLUME = 591  # of the U.S. Reports. Higher numbers in the source are mistakes.
# The second series of the Lawyers' Edition starts here. The source also gives it to 910 older rows.
SECOND_SERIES = date(1956, 10, 1)
_CITE = re.compile(r"(\d+) (U\.S\.|S\. Ct\.|L\. Ed\.(?: 2d)?) (\d+)")
_SHORT = {"U.S.": "", "S. Ct.": "S", "L. Ed.": "L", "L. Ed. 2d": "M"}


def case_lines(rows: Iterable[tuple[str, date, list[str]]]) -> list[str]:
    """One line for each decision: its U.S. citation, date, other citations and name.

    "347 483|1954-05-17|74S686 98M873|Brown v. Board of Education"
    """
    lines = []
    for name, decided, citations in rows:
        found = defaultdict(set)
        for cite in citations:
            if m := _CITE.fullmatch(cite):
                if m[2] == "U.S." and not 1 <= int(m[1]) <= LAST_VOLUME:
                    continue
                old = isinstance(decided, date) and decided < SECOND_SERIES
                reporter = "L. Ed." if old and m[2] == "L. Ed. 2d" else m[2]
                found[_SHORT[reporter]].add((int(m[1]), int(m[3])))
        others = [f"{v}{kind}{p}" for kind in "SLM" for v, p in sorted(found[kind])]
        name = " ".join(name.replace("|", " ").split())
        for volume, page in sorted(found[""]) or ([(0, 0)] if others else []):
            line = f"{volume or ''} {page or ''}".strip()
            lines.append((volume, page, f"{line}|{decided}|{' '.join(others)}|{name}"))
    return [line for *_, line in sorted(set(lines))]


def order_lines(pages: Iterable[tuple[int, int]]) -> list[str]:
    """Pages with orders only, such as a refusal to hear a case: "535 1096 1 1 3" is the volume,
    the first page, and the steps to the next pages."""
    volumes = defaultdict(set)
    for volume, page in pages:
        volumes[volume].add(page)
    lines = []
    for volume, found in sorted(volumes.items()):
        ordered = sorted(found)
        steps = (b - a for a, b in zip(ordered, ordered[1:], strict=False))
        lines.append(" ".join(map(str, [volume, ordered[0], *steps])))
    return lines


def overruled_list(table: Iterable[Row], notices: Iterable[dict]) -> list[dict]:
    """The official table as printed, and the project's own notices, each with its source."""
    found = [
        {
            "cite": old.cite, "name": old.name, "decided": old.year, "by": row.overruling.name,
            "by_cite": row.overruling.cite or f"No. {row.overruling.docket}",
            "year": row.overruling.year, "part": old.in_part, "source": "table",
        }
        for row in table for old in row.overruled if old.cite
    ]  # fmt: skip
    replaced = {(x["cite"], x["replaces"]) for x in notices if x.get("replaces")}
    found = [x for x in found if (x["cite"], x["year"]) not in replaced]
    return found + [{k: v for k, v in x.items() if k != "replaces"} for x in notices]


def moved(entries: Iterable[dict], decisions: Iterable[tuple[str, date, list[str]]]) -> list[dict]:
    """Entries whose printed page is not where the decision starts, once more with the right page.

    The table has misprints. If no decision of that name is on the page, but exactly one of that
    volume and year has the name, that one is meant. The printed citation stays in the list too,
    because others may copy it."""
    places = defaultdict(list)
    for name, decided, citations in decisions:
        for cite in citations:
            if m := _CITE.fullmatch(cite):
                if m[2] == "U.S.":
                    places[int(m[1])].append((cite, name, int(str(decided)[:4])))
    found = []
    for x in entries:
        near = places[int(x["cite"].split()[0])]
        if any(
            cite == x["cite"] and same_name(x["name"], name) != "none" for cite, name, _ in near
        ):
            continue
        meant = {
            cite for cite, name, year in near
            if year == x["decided"] and same_name(x["name"], name) == "both"
        }  # fmt: skip
        if len(meant) == 1:
            found.append({**x, "cite": meant.pop(), "printed": x["cite"]})
    return found


def split(rows: list[tuple], more: dict[int, list[str]]) -> tuple[list[tuple], set]:
    """The decisions with all their citations, and the U.S. pages that have only orders.

    A row is a decision if it was ever cited, has a long text, or is in the front part of a recent
    volume. *Ramos v. Louisiana* is there without any text."""
    decisions, pages = [], set()
    for number, name, decided, citations, real in rows:
        recent = more.get(number, [])
        if real or any(int(x.split()[-1]) < volumes.ORDERS for x in recent):
            decisions.append((name, decided, [*citations, *recent]))
        else:
            found = (_CITE.fullmatch(x) for x in [*citations, *recent])
            pages |= {(int(m[1]), int(m[3])) for m in found if m and m[2] == "U.S."}
    return decisions, pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--web", type=Path, default=Path("web"))
    args = parser.parse_args()
    raw, out = args.data / "raw", args.web / "data"
    out.mkdir(exist_ok=True)
    table_file = raw / "overruled_table_2022.pdf"
    citations = raw / Path(volumes.CITATIONS[0]).name
    books = {volume: raw / f"us_reports_{volume}.pdf" for volume in volumes.VOLUMES}
    wanted = [(table_file, official_table.URL, official_table.SHA256)]
    wanted += [(citations, *volumes.CITATIONS)]
    wanted += [(file, *volumes.VOLUMES[volume][:2]) for volume, file in books.items()]
    for file, url, sha256 in wanted:
        if not file.exists():
            download(url, file, sha256)
    rows = duckdb.execute(
        """select id, coalesce(case_name, case_name_full, ''), date_filed, coalesce(citations, []),
                  citation_count > 0
                  or list_sum(list_transform(opinions, x -> length(x.opinion_text))) > $long
           from read_parquet($p) where date_filed <= $last""",
        {"p": str(raw / "scotus_*.parquet"), "long": LONG, "last": CUTOFF},
    ).fetchall()
    numbers = {row[0] for row in rows}
    decisions, pages = split(rows, volumes.courtlistener(citations, numbers))
    more = list(volumes.LISTED)
    for volume, file in books.items():
        front = read_pdf(file.read_bytes())[:200]
        more += volumes.decisions_in(volumes.table_of_cases(front), volume)
    decisions = volumes.merge(decisions, more)
    cases = case_lines(decisions)
    decided = {tuple(map(int, line.split("|")[0].split())) for line in cases if line[0] != "|"}
    table = official_table.parse_table(official_table.find_table(read_pdf(table_file.read_bytes())))
    notices = json.loads((args.web / "notices.json").read_text("utf-8"))
    overruled = overruled_list(table, notices)
    corrected = moved(overruled, decisions)
    orders = pages - decided
    (out / "cases.txt").write_text("\n".join(cases) + "\n", "utf-8")
    (out / "orders.txt").write_text("\n".join(order_lines(orders)) + "\n", "utf-8")
    (out / "overruled.json").write_text(
        json.dumps(overruled + corrected, ensure_ascii=False), "utf-8"
    )
    distinct = {line.split("|", 1)[1] for line in cases}  # some start on several pages
    print(f"{len(distinct)} decisions, {len(orders)} pages with orders only")
    print(f"{len(overruled)} overrulings, {len(notices)} of them from notices.json")
    print(f"{len(corrected)} printed with a page where the decision does not start")
    for file in sorted(out.iterdir()):
        print(f"{file.name}: {file.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
