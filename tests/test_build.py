"""The whole pipeline on a two-decision corpus."""

import json

import duckdb
from test_scdb import write

from counselrag.ingest.build import build


def test_builds_clean_tables(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write(raw / "scdb_legacy.zip", "utf-8")
    write(
        raw / "scdb_modern.zip",
        "utf-8",
        caseId="2021-001",
        dateDecision="6/24/2022",
        usCite="597 U.S. 215",
    )
    duckdb.sql(
        f"""
        copy (
            select 7 as id, date '1954-05-17' as date_filed, 'Brown v. Board' as case_name,
                   null::varchar as case_name_full, ['347 U.S. 483'] as citations,
                   9 as citation_count,
                   [{{'type': '010combined', 'author_str': null::varchar, 'opinion_text':
                     'MR. CHIEF JUSTICE WARREN delivered the opinion of the Court.' || chr(10)
                     || 'Reversed.'}}] as opinions
        ) to '{raw}/scotus_00.parquet' (format parquet)
        """
    )
    result = build(tmp_path)

    # The 2022 decision is after the cutoff, so it is not part of the corpus at all.
    assert (result["decisions"], result["matched"], result["with_text"]) == (1, 1, 1)
    assert result["opinions"] == {"majority": 1}
    assert result["matched_without_court_opinion"] == []
    assert result["by_decade"][1950] == {"decisions": 1, "matched": 1, "with_text": 1}
    assert json.loads((tmp_path / "clean/report.json").read_text())["missing"] == []

    [case] = duckdb.sql(f"select * from '{tmp_path}/clean/cases.parquet'").fetchall()
    [opinion] = duckdb.sql(
        f"select opinion_id, type, text from '{tmp_path}/clean/opinions.parquet'"
    ).fetchall()
    assert "1953-069" in case
    assert opinion[0] == "1953-069/0"
    assert opinion[2].endswith("Reversed.")
