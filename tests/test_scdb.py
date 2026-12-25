import csv
import dataclasses
import io
import zipfile

import pytest

from counselrag.ingest.scdb import Decision, read_scdb

ROW = {
    "caseId": "1953-069",
    "caseName": "BROWN v. BOARD OF EDUCATION",
    "dateDecision": "5/17/1954",
    "term": "1953",
    "usCite": "347 U.S. 483",
    "sctCite": "74 S. Ct. 686",
    "docket": "1",
    "decisionType": "1",
    "minVotes": "0",
    "precedentAlteration": "SECRET",
    "caseDisposition": "SECRET",
    "partyWinning": "SECRET",
}


def write(path, encoding, **changes):
    out = io.StringIO()
    writer = csv.DictWriter(out, ROW)
    writer.writeheader()
    writer.writerow(ROW | changes)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("SCDB.csv", out.getvalue().encode(encoding))
    return path


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_reads_every_encoding_in_use(tmp_path, encoding):
    [found] = read_scdb(write(tmp_path / "x.zip", encoding, caseName="PEÑA v. O’BRIEN"))
    assert found.name == "PEÑA v. O’BRIEN"
    assert (found.decided.isoformat(), found.plurality, found.dissent_votes) == (
        "1954-05-17",
        False,
        0,
    )


def test_plurality_and_missing_votes(tmp_path):
    [found] = read_scdb(write(tmp_path / "x.zip", "utf-8", decisionType="7", minVotes=""))
    assert (found.plurality, found.dissent_votes) == (True, None)


def test_benchmark_answers_are_never_loaded(tmp_path):
    assert "SECRET" not in repr(read_scdb(write(tmp_path / "x.zip", "utf-8")))
    fields = " ".join(f.name for f in dataclasses.fields(Decision)).lower()
    for answer in ("alteration", "precedent", "disposition", "winning"):
        assert answer not in fields
