"""The graph database, on ten invented decisions."""

from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from counselrag.graph.store import OVERRULINGS, Graph, Link, build, main

# id, name, decided, listed, citations, source row
CASES = [
    ("a", "ALPHA v. BETA", date(1900, 3, 1), True, ["716 SCT 1138", "763 US 537"], 1),
    ("b", "GAMMA v. DELTA COMPANY", date(1910, 3, 1), True, ["770 US 10"], 2),
    # Two decisions that were reported together. The source has one row for both.
    ("c", "EPSILON v. ZETA", date(1920, 3, 1), True, ["780 US 1", "780 US 3"], 3),
    ("d", "EPSILON v. THETA", date(1920, 3, 8), True, ["780 US 1", "780 US 3"], 3),
    ("e", "BETA v. ALPHA", date(1930, 3, 1), True, ["735 LED2D 147", "790 US 5"], 4),
    ("f", "OMEGA v. SIGMA", date(1940, 3, 1), True, ["795 US 5"], 5),
    ("g", "KAPPA v. NATIONAL LABOR RELATIONS BOARD", date(1950, 3, 1), True, ["798 US 5"], 6),
    ("h", "RHOMBUS v. LAMBDA", date(2019, 3, 1), True, [], 7),
    ("i", "GAMMA v. UPSILON", date(1960, 3, 1), True, ["799 US 5"], None),
    ("cl:9", "Order v. Nobody", date(1900, 3, 1), False, ["763 US 537"], None),
]
OPINIONS = [
    ("a/0", "a", "majority", "Iota"), ("b/0", "b", "majority", "Iota"),
    ("b/1", "b", "dissent", "Chi"), ("c/0", "c", "majority", ""), ("d/0", "d", "majority", ""),
    ("e/0", "e", "majority", "Psi"), ("e/1", "e", "dissent", "Chi"),
    ("f/0", "f", "combined_unsplit", ""), ("g/0", "g", "concur_dissent", "Phi"),
    ("h/0", "h", "majority", "Eta"),
]  # fmt: skip
CITES = [
    ("b/0", "a", 1), ("b/1", "a", 2), ("c/0", "a", 5), ("d/0", "a", 5), ("e/0", "a", 1),
    ("e/0", "b", 2), ("f/0", "a", 1), ("g/0", "a", 1), ("h/0", "a", 1), ("e/0", "cl:9", 1),
]  # fmt: skip
OWN = {
    "overruled": "a", "overruling": "e", "opinion_id": "e/0", "start": 3, "end": 9,
    "evidence": "Alpha is overruled.", "scope": "part", "confidence": 0.8, "extractor": "test-1",
}  # fmt: skip
LATER = OWN | {
    "opinion_id": "f/0", "evidence": "Alpha, overruled by Beta.", "scope": "whole",
    "confidence": 0.9,
}  # fmt: skip
UNNAMED = OWN | {
    "overruled": "b", "overruling": None, "opinion_id": "g/0", "evidence": "Gamma, since overruled",
}  # fmt: skip


def write(data, overrulings=None, cases=CASES, opinions=OPINIONS, cites=CITES):
    for folder in ("graph", "clean"):
        (data / folder).mkdir(parents=True, exist_ok=True)
    keys = ("case_id", "name", "decided", "listed", "citations")
    tables = {
        "graph/cases": [dict(zip(keys, row[:5], strict=True)) for row in cases],
        "graph/cites": [
            {"opinion_id": o, "cited": c, "times": n, "extractor": "test-1", "how": "page and name"}
            for o, c, n in cites
        ],
        "clean/cases": [
            {"scdb_id": i, "row_id": row, "us_cite": "780 U.S. 3" if i == "d" else None}
            for i, *_, row in cases if row
        ],
        "clean/opinions": [
            dict(zip(("opinion_id", "scdb_id", "type", "author"), row, strict=True))
            for row in opinions
        ],
    }  # fmt: skip
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), data / f"{name}.parquet")
    if overrulings is not None:
        table = pa.Table.from_pylist(overrulings, OVERRULINGS)
        pq.write_table(table, data / "graph/overrulings.parquet")


def load(data):
    build(data, data / "test.lbug")
    return Graph(data / "test.lbug")


def test_a_graph_has_every_row(tmp_path):
    write(tmp_path, [OWN, LATER, UNNAMED])
    rows = build(tmp_path, tmp_path / "test.lbug")["rows"]
    assert rows == {
        "CaseNode": 10, "Opinion": 10, "HAS_OPINION": 10, "CITES": 10,
        "OVERRULES": 2, "DESCRIBED_AS_OVERRULED": 2,
    }  # fmt: skip


def test_both_ends_of_a_citation(tmp_path):
    write(tmp_path)
    graph = load(tmp_path)
    assert graph.citing("b") == [Link("e", "majority", "Psi", 2, "page and name")]
    assert [x.case_id for x in graph.cited("e")] == ["a", "b", "cl:9"]
    assert graph.citing("zz") == graph.cited("zz") == []
    assert {c.case_id: c.times_cited for c in graph.cases()}["a"] == 8


def test_an_older_table_does_not_say_how_a_link_was_made(tmp_path):
    write(tmp_path)
    path = tmp_path / "graph/cites.parquet"
    pq.write_table(pq.read_table(path).drop_columns("how"), path)
    assert load(tmp_path).citing("b") == [Link("e", "majority", "Psi", 2, None)]


def test_a_case_has_its_own_citation_first(tmp_path):
    write(tmp_path)
    cases = {c.case_id: c for c in load(tmp_path).cases()}
    assert cases["d"].citations == ("780 US 3", "780 US 1")  # from a row with two decisions
    assert cases["c"].source_row == cases["d"].source_row and cases["i"].source_row is None


def test_each_passage_is_read_once(tmp_path):
    write(tmp_path, [OWN, LATER, UNNAMED])
    graph = load(tmp_path)
    assert graph.has_overrulings
    assert [(x.overruling, x.said_in) for x in graph.overrulings("a")] == [("e", "e"), ("e", "f")]
    assert [(x.overruling, x.said_in) for x in graph.overrulings("b")] == [(None, "g")]


@pytest.mark.parametrize(
    "wrong",
    [
        {"overruled": "g"},  # newer than the decision that overrules it
        {"overruling": "g"},  # an opinion of 1930 cannot describe a decision of 1950
        {"overruled": "e"},  # itself
        {"overruled": "zz"},
        {"overruling": "zz"},
        {"opinion_id": "zz/0"},
        {"scope": "some"},
    ],
)
def test_an_impossible_overruling_stops_the_build_and_leaves_the_old_graph(tmp_path, wrong):
    write(tmp_path, [OWN])
    load(tmp_path).close()
    write(tmp_path, [OWN, OWN | wrong])
    with pytest.raises(ValueError, match="1 impossible overrulings"):
        build(tmp_path, tmp_path / "test.lbug")
    assert len(Graph(tmp_path / "test.lbug").overrulings("a")) == 1


def test_a_missing_database_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="counselrag.graph.store"):
        Graph(tmp_path / "test.lbug")


def test_the_file_goes_into_the_data_folder_that_was_named(tmp_path, monkeypatch):
    """It once went to the current folder, and an old graph stayed in use without a word."""
    write(tmp_path / "data", [OWN])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["store", "--data", str(tmp_path / "data")])
    main()
    assert (tmp_path / "data" / "graph" / "benchmark.lbug").exists()
