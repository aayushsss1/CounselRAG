"""Measure how well one combined text is divided into opinions.

    python -m counselrag.ingest.check_split --data data

Some decisions come both as one combined text and as separately labelled opinions. This divides
the combined text, then uses the labels to see where the words of each dissent ended up. The
worst outcome is a dissent credited to the Court. The rules in ``text.py`` were adjusted while
looking at these same decisions, so the result describes this dataset and is not a blind test.

The build itself uses the labels for most of these decisions. So this measures the rules for
combined texts and slip opinions, not every opinion in the output.
"""

import argparse
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb

from .text import DISSENT, MAJORITY, MIXED, PLURALITY, UNSPLIT, choose_opinions, clean, decode

ERAS = ((1875, "before 1875"), (1946, "1875-1945"), (1970, "1946-1969"), (2010, "1970-2009"))
_MIN_DISSENT = 600  # characters; shorter ones are notes, not opinions


def _era(year: int) -> str:
    return next((name for end, name in ERAS if year < end), "2010 onwards")


def _phrases(text: str, step: int = 1) -> set[tuple[str, ...]]:
    """Every run of six words, which is long enough to be specific to one opinion."""
    words = re.findall(r"[a-z]{2,}", clean(text).lower())
    return {tuple(words[i : i + 6]) for i in range(0, len(words) - 5, step)}


def _score_file(job: tuple[Path, Path]) -> dict[str, Counter]:
    path, cases = job
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("set enable_progress_bar = false")
        found = db.execute(
            """
            select year(c.decided), c.dissent_votes, r.opinions
            from read_parquet($rows) r join read_parquet($cases) c on c.row_id = r.id
            where c.dissent_votes > 0
            """,
            {"rows": str(path), "cases": str(cases)},
        ).fetchall()
    scores: dict[str, Counter] = defaultdict(Counter)
    for year, votes, source in found:
        labelled = defaultdict(str)
        for opinion in source:
            labelled[opinion["type"]] += " " + decode(opinion["opinion_text"] or "")
        dissent = labelled["040dissent"] + labelled["035concurrenceinpart"]
        if not (labelled["010combined"] and labelled["020lead"] and len(dissent) > _MIN_DISSENT):
            continue
        placed = defaultdict(set)
        for opinion in choose_opinions([o for o in source if o["type"] == "010combined"], votes):
            placed[opinion.type] |= _phrases(opinion.text)
        expected = _phrases(dissent, step=5)
        as_dissent = expected & (placed[DISSENT] | placed[MIXED])
        as_court = (expected & (placed[MAJORITY] | placed[PLURALITY])) - as_dissent
        scores[_era(year)] += Counter(
            decisions=1,
            phrases=len(expected),
            found=len(as_dissent),
            court=len(as_court),
            unclear=len((expected & placed[UNSPLIT]) - as_dissent - as_court),
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the division of combined texts.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data
    jobs = [(p, data / "clean/cases.parquet") for p in sorted(data.glob("raw/scotus_*.parquet"))]
    total: dict[str, Counter] = defaultdict(Counter)
    with ProcessPoolExecutor(4) as pool:
        for scores in pool.map(_score_file, jobs):
            for era, score in scores.items():
                total[era] += score
    print("| Period | Decisions | Dissent text found | Credited to the Court | Marked unclear |")
    print("|---|---|---|---|---|")
    for era in [name for _, name in ERAS] + ["2010 onwards"]:
        s = total[era]
        shares = (
            f"{100 * s[k] / max(1, s['phrases']):.1f}%" for k in ("found", "court", "unclear")
        )
        print(f"| {era} | {s['decisions']:,} | {' | '.join(shares)} |")


if __name__ == "__main__":
    main()
