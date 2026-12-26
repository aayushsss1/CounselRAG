from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq

from counselrag.graph.check_links import NOTICE, THEIRS, compare


def test_links_are_compared_and_the_notice_is_kept_apart(tmp_path):
    for folder in ("raw", "clean", "graph"):
        (tmp_path / folder).mkdir()
    years = {1: 2001, 2: 1950, 3: 1960, 4: 1906}
    cites = {1: "700 U.S. 1", 2: "701 U.S. 1", 3: "702 U.S. 1", 4: NOTICE}
    write(
        tmp_path / "clean/cases.parquet",
        [
            {"scdb_id": f"s{n}", "row_id": n, "decided": date(year, 1, 1), "us_cite": cites[n]}
            for n, year in years.items()
        ],
    )
    write(
        tmp_path / "raw/scotus_1.parquet",
        [{"id": n, "opinions": [{"opinion_id": n * 10}]} for n in years],
    )
    write(
        tmp_path / "raw" / THEIRS,
        [{"citing": 10, "cited": n} for n in (20, 30, 40)],
    )
    # A link to a later decision cannot be right, so it is left out.
    write(
        tmp_path / "graph/mentions.parquet",
        [{"citing": "s1", "cited": "s2"}, {"citing": "s2", "cited": "s1"}],
    )
    result = compare(tmp_path)
    assert "1950" not in result
    assert result["2000"] == {
        "both": 1,
        "only theirs": 1,
        "notice before the syllabus": 1,
        "of theirs, found by us": 0.5,
        "of ours, found by them": 1.0,
    }


def write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
