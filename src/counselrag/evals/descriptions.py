"""Describe a decision in a judge's words, for questions that do not name it.

Keyword search nearly solves questions that name a case. Judges often sum up a decision in
brackets, as in "(holding that a search needs a warrant)". CourtListener publishes these
notes. They were written by people, so no language model had a part in the questions.
"""

import bz2
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from .reading import short_names

FILE = "parentheticals-2026-09-30.csv.bz2"
URL = f"https://com-courtlistener-storage.s3-us-west-2.amazonaws.com/bulk-data/{FILE}"
SHA256 = "dbbd1d6030033f06950901d36aea93032d1e59e4f3d46a19369759787bee8fcc"

_START = re.compile(
    r"(?i)(?:holding|upholding|invalidating|striking down|sustaining|ruling|concluding"
    r"|determining|finding|recognizing|rejecting|refusing|allowing|permitting|requiring"
    r"|approving|declaring)\b(?! (?:the )?same\b)"
)
_GIVES_AWAY = re.compile(  # what became of the case, or the name of another one
    r"(?i)overrul|overturn|abrogat|supersed|no longer|disapprov|repudiat|abandon|good law"
    r"|stare decisis|\blater\b|subsequent|\bv\.|\d+ U\. ?S\.|\b(?:ante|supra|quoting|citing)\b"
    r"|dissent|concurr|plurality|per curiam|emphasis"
)


def keep_known(source: Path, destination: Path, opinion_ids: set[int]) -> int:
    """Keep the notes about opinions we hold. The whole file has several million."""
    known, kept = pa.array(sorted(opinion_ids), pa.int64()), []
    quoted = csv.ParseOptions(newlines_in_values=True, escape_char="\\")
    with bz2.open(source) as stream:
        for batch in csv.open_csv(stream, csv.ReadOptions(block_size=1 << 25), quoted):
            table = pa.table({
                "text": batch["text"].cast(pa.string()),
                "score": batch["score"].cast(pa.float64()),
                "opinion": batch["described_opinion_id"].cast(pa.int64()),
            })  # fmt: skip
            kept.append(table.filter(pc.is_in(table["opinion"], value_set=known)))
    table = pa.concat_tables(kept)
    pq.write_table(table, destination)
    return len(table)


def usable(text: str, name: str) -> bool:
    """Long enough to tell the case from others, without its name or its later history."""
    return (
        bool(_START.match(text))
        and 9 <= len(text.split()) <= 45
        and not _GIVES_AWAY.search(text)
        and not any(re.search(rf"(?i)\b{re.escape(n)}\b", text) for n in short_names(name))
    )


def clean(text: str) -> str:
    """Drop quotation marks, editors' brackets and page numbers inside a note.

    More controls than overruled cases had quotation marks, which would have been a hint.
    """
    text = re.sub(r"\*\d+|[\"“”‘\[\]]", "", text).replace("’", "'")
    text = re.sub(r"(?<![\w])'|(?<=[^s\W])'(?!\w)", "", text)
    return re.sub(r"\s+", " ", text).strip(" .;,")


def best(notes: list[tuple[str, float]], name: str) -> str | None:
    """CourtListener scores each note by how typical it is of all notes about the opinion."""
    found = [(score, clean(text)) for text, score in notes]
    return max(((s, text) for s, text in found if usable(text, name)), default=(0, None))[1]
