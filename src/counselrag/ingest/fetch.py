"""Download the source files and keep only what the project needs.

The opinions dataset is about 32 GB, so each file is downloaded, filtered to Supreme Court
rows and deleted before the disk fills up. Finished files are skipped on the next run.
"""

import hashlib
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from . import sources

USER_AGENT = "opinion-ingest/0.1"  # says plainly that this is a script
CHUNK = 1 << 20


class ChecksumError(RuntimeError):
    """The downloaded bytes are not the ones this project was built on."""


def download(url: str, destination: Path, sha256: str) -> None:
    """Stream a URL to disk. The file only appears at its final path if the checksum matches."""
    partial = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(CHUNK):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise ChecksumError(f"{url} does not match the expected checksum")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def keep_court(source: Path, destination: Path, court: str = sources.COURT) -> int:
    """Write the rows for one court to a new Parquet file and return how many there were."""
    partial = destination.with_name(destination.name + ".part")
    with duckdb.connect(config={"memory_limit": "3GB", "threads": 4}) as db:
        db.execute("set enable_progress_bar = false")
        db.execute(
            f"""
            copy (
                select id, date_filed, case_name, case_name_full, citations, citation_count,
                       precedential_status, judges, opinions
                from read_parquet($source) where court_full_name = $court
            ) to '{partial}' (format parquet, compression zstd)
            """,
            {"source": str(source), "court": court},
        )
        count = db.execute("select count(*) from read_parquet($p)", {"p": str(partial)}).fetchone()
    partial.replace(destination)
    return count[0]


def list_opinion_files() -> list[dict]:
    request = urllib.request.Request(sources.COLD_LISTING, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        entries = json.load(response)
    return [
        {"url": sources.COLD_FILE.format(path=e["path"]), "sha256": e["lfs"]["oid"]}
        for e in sorted(entries, key=lambda e: e["path"])
        if e["path"].endswith(".parquet")
    ]


def fetch_opinions(raw: Path, files: list[dict] | None = None, workers: int = 3) -> int:
    """Fetch every opinion file and return the total number of rows kept."""
    raw.mkdir(parents=True, exist_ok=True)
    check_revision(raw)
    files = list_opinion_files() if files is None else files
    one_filter_at_a_time = threading.Lock()  # each filter can use a few GB of memory

    def fetch(item: tuple[int, dict]) -> int:
        number, file = item
        destination = raw / f"scotus_{number:02d}.parquet"
        if not destination.exists():
            whole = raw / f"download_{number:02d}.parquet"
            try:
                download(file["url"], whole, file["sha256"])
                with one_filter_at_a_time:
                    keep_court(whole, destination)
            finally:
                whole.unlink(missing_ok=True)
        with duckdb.connect() as db:
            path = {"p": str(destination)}
            rows = db.execute("select count(*) from read_parquet($p)", path).fetchone()[0]
        print(f"[{number + 1}/{len(files)}] {rows:,} Supreme Court rows", flush=True)
        return rows

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(fetch, enumerate(files)))


def check_revision(raw: Path) -> None:
    """Refuse to mix files from two versions of the opinions dataset."""
    note = raw / "opinions_revision.txt"
    if note.exists() and note.read_text().strip() != sources.COLD_REVISION:
        raise SystemExit(f"{raw} holds another version of the opinions. Move it away first.")
    if not note.exists() and any(raw.glob("scotus_*.parquet")):
        raise SystemExit(f"{raw} holds opinions of an unknown version. Move them away first.")
    note.write_text(sources.COLD_REVISION + "\n")


def check_scdb(raw: Path) -> None:
    """Make sure the two SCDB files are there and are the expected version.

    They are downloaded by hand. The site refuses scripts, and its terms (non-commercial use)
    are worth seeing before using the data.
    """
    problems = []
    for name, file in sources.SCDB_FILES.items():
        path = raw / f"scdb_{name}.zip"
        if not path.exists():
            problems.append(f"Missing: {path}\n  Get it from {file['page']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            problems.append(f"Not the expected version: {path}\n  Get it from {file['page']}")
    if problems:
        raise SystemExit(
            "The Supreme Court Database has to be downloaded by hand, once. On each page, choose "
            "the CSV organized by Supreme Court citation and save it under the name shown.\n\n"
            + "\n".join(problems)
        )
