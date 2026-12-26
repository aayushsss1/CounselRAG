"""The whole build on three invented decisions."""

import json
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
from test_scdb import write as write_scdb

from counselrag.graph.build import build

FIRST = "MR. JUSTICE ONE delivered the opinion. Nothing is cited here."
SECOND = (
    "See Alpha v. Beta, 700 U.S. 10, 12 (1950). Alpha, supra. Id., at 13. "
    "See also Small v. Order, 700 U.S. 900 (1950)."
)


def test_build_and_match_again(tmp_path):
    for folder in ("raw", "clean"):
        (tmp_path / folder).mkdir()
    listed = [
        ("a", "ALPHA v. BETA", "1/2/1950", "700 U.S. 10", 1, FIRST),
        ("b", "GAMMA v. DELTA", "1/2/1960", "701 U.S. 20", 2, SECOND),
    ]
    for number, (case, name, day, cite, _, _) in enumerate(listed):
        path = tmp_path / f"raw/scdb_{number}.zip"
        write_scdb(path, "utf-8", caseId=case, caseName=name, dateDecision=day,
                   usCite=cite, sctCite="")  # fmt: skip
    table(
        tmp_path / "raw/scotus_1.parquet",
        [
            {"id": row, "case_name": name, "case_name_full": "", "citations": [cite],
             "date_filed": date(1950, 1, 2), "opinions": [{"opinion_text": text}]}
            for name, cite, row, text in [
                *((x[1], x[3], x[4], x[5]) for x in listed),
                ("Small v. Order", "700 U.S. 900", 3, "Denied."),
            ]
        ],
    )  # fmt: skip
    table(
        tmp_path / "clean/cases.parquet",
        [{"scdb_id": x[0], "row_id": x[4], "citations": [x[3]]} for x in listed],
    )
    table(
        tmp_path / "clean/opinions.parquet",
        [{"opinion_id": f"{x[0]}/0", "scdb_id": x[0], "text": x[5]} for x in listed],
    )

    result = build(tmp_path, workers=1)
    links = pq.read_table(tmp_path / "graph/cites.parquet").to_pylist()
    assert [(x["opinion_id"], x["cited"], x["times"], x["how"]) for x in links] == [
        ("b/0", "a", 3, "page and name"),
        ("b/0", "cl:3", 1, "page and name"),
    ]
    mentions = pq.read_table(tmp_path / "graph/mentions.parquet").to_pylist()
    assert [m["how"] for m in mentions] == ["page and name", "supra", "id", "page and name"]
    assert SECOND[mentions[0]["start"] : mentions[0]["end"]] == "700 U.S. 10"
    nodes = pq.read_table(tmp_path / "graph/cases.parquet").to_pylist()
    assert {(n["case_id"], n["listed"]) for n in nodes} == {
        ("a", True), ("b", True), ("cl:3", False),
    }  # fmt: skip
    assert (result["links"], result["opinions citing a decision"]) == (2, 1)
    assert json.loads((tmp_path / "graph/citations_report.json").read_text("utf-8")) == result

    # Matching again must not need the texts, only the citations found before.
    assert build(tmp_path, workers=1, relink=True) == result


def table(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
