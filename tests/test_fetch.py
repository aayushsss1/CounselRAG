import hashlib

import duckdb
import pytest

from counselrag.ingest import fetch, sources


@pytest.fixture
def source(tmp_path):
    """A tiny file with the columns of the real dataset, plus one the project does not keep."""
    path = tmp_path / "source.parquet"
    duckdb.sql(
        f"""
        copy (
            select i as id, date '1954-05-17' as date_filed, 'Case ' || i as case_name,
                   null::varchar as case_name_full, ['347 U.S. ' || i] as citations,
                   5 as citation_count, 'Published' as precedential_status,
                   null::varchar as judges,
                   [{{'type': '010combined', 'opinion_text': 'x'}}] as opinions,
                   if(i < 3, '{sources.COURT}', 'Supreme Court of Ohio') as court_full_name,
                   'not needed' as summary
            from range(5) t(i)
        ) to '{path}' (format parquet)
        """
    )
    return {"url": path.as_uri(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_keeps_only_the_court_and_cleans_up(source, tmp_path):
    raw = tmp_path / "raw"
    assert fetch.fetch_opinions(raw, [source, source]) == 6
    assert sorted(p.name for p in raw.glob("*parquet*")) == [
        "scotus_00.parquet",
        "scotus_01.parquet",
    ]
    columns = duckdb.sql(f"select * from '{raw}/scotus_00.parquet'").columns
    assert "opinions" in columns
    assert "summary" not in columns


def test_finished_files_are_not_downloaded_again(source, tmp_path):
    raw = tmp_path / "raw"
    fetch.fetch_opinions(raw, [source])
    gone = {"url": "file:///does/not/exist", "sha256": ""}
    assert fetch.fetch_opinions(raw, [gone]) == 3


def test_wrong_bytes_are_rejected_and_removed(source, tmp_path):
    raw = tmp_path / "raw"
    with pytest.raises(fetch.ChecksumError):
        fetch.fetch_opinions(raw, [source | {"sha256": "0" * 64}])
    assert list(raw.glob("*parquet*")) == []


def test_two_versions_of_the_opinions_are_never_mixed(tmp_path):
    fetch.check_revision(tmp_path)
    fetch.check_revision(tmp_path)  # the same version is fine
    (tmp_path / "opinions_revision.txt").write_text("another")
    with pytest.raises(SystemExit, match="another version"):
        fetch.check_revision(tmp_path)


def test_opinions_of_unknown_version_are_refused(tmp_path):
    (tmp_path / "scotus_00.parquet").touch()
    with pytest.raises(SystemExit, match="unknown version"):
        fetch.check_revision(tmp_path)


def test_missing_case_lists_are_explained_together(tmp_path):
    with pytest.raises(SystemExit) as stop:
        fetch.check_scdb(tmp_path)
    message = str(stop.value)
    assert "scdb_modern.zip" in message and "scdb_legacy.zip" in message
    assert "https://scdb.la.psu.edu/data/" in message


def test_another_version_of_the_case_list_is_refused(tmp_path, monkeypatch):
    good = b"the expected bytes"
    file = {"page": "https://example.org", "sha256": hashlib.sha256(good).hexdigest()}
    monkeypatch.setattr(fetch.sources, "SCDB_FILES", {"modern": file})
    (tmp_path / "scdb_modern.zip").write_bytes(good)
    fetch.check_scdb(tmp_path)
    (tmp_path / "scdb_modern.zip").write_bytes(b"a newer release")
    with pytest.raises(SystemExit, match="Not the expected version"):
        fetch.check_scdb(tmp_path)
