import hashlib
import json

import pytest

from counselrag.evals.key import Overruled
from counselrag.evals.seal import divide_again, final_labels, records, write


def entry(n, group="", part=""):
    cite = f"{800 + n} U.S. 1"
    return Overruled(f"old{n}", cite, f"Old{n} v. Case", 1900 + n, (f"new{n}",),
                     (f"New{n} v. Case",), (1950,), False, group or f"g{n}", part)  # fmt: skip


def item(number, kind, case_id):
    return {"item": number, "kind": kind, "case_id": case_id}


def test_the_owner_settles_open_items_and_can_contest_settled_ones():
    items = [item("1", "overruled", "a"), item("2", "overruled", "b"), item("3", "overruled", "c"),
             item("4", "control", "d"), item("5", "control", "e"), item("6", "control", "f"),
             item("7", "control", "g"), item("8", "overruled", "a"),
             ]  # fmt: skip
    status = {"1": "settled", "2": "owner", "3": "owner", "4": "settled", "5": "settled",
              "6": "excluded", "7": "settled", "8": "repeat"}  # fmt: skip
    owner = {n: {"answer": x} for n, x in {
        "1": "overruled_in_part", "2": "rejected_without_saying_so", "3": "cannot_tell",
        "4": "overruled", "7": "cannot_tell",
    }.items()}  # fmt: skip
    labels, checks = final_labels(items, status, owner)
    assert labels == {"a": "overruled", "b": "overruled", "c": "contested", "d": "contested",
                      "e": "control", "f": "excluded", "g": "contested"}  # fmt: skip
    assert checks == {"agreed": 1, "differed": 1, "unsure": 1}


@pytest.mark.parametrize("state", ["owner", "not read yet", "third reading"])
def test_unfinished_items_stop_the_seal(state):
    with pytest.raises(ValueError):
        final_labels([item("1", "overruled", "a")], {"1": state}, {})


def test_one_confirmed_overruling_is_enough():
    items = [item("1", "overruled", "a"), item("2", "overruled", "a")]
    labels, _ = final_labels(
        items, {"1": "owner", "2": "settled"}, {"1": {"answer": "cannot_tell"}}
    )
    assert labels == {"a": "overruled"}


def test_controls_follow_their_match_and_leave_with_it():
    entries = [entry(1, part="test"), entry(2, part="dev")]
    pairs = [{"overruled": f"old{n}", "control": f"c{n}", "as_of": "1950-01-01", "hard": True}
             for n in (1, 2)]  # fmt: skip
    about = {f"c{n}": {"cite": f"{900 + n} U.S. 1", "name": "C", "year": 1901} for n in (1, 2)}
    labels = {"old1": "overruled", "old2": "contested", "c1": "control", "c2": "control"}
    found = records(entries, pairs, labels, about)
    assert [(r["label"], r["group"], r["part"]) for r in found] == [
        ("overruled", "g1", "test"), ("contested", "g2", "dev"), ("control", "g1", "test")
    ]  # fmt: skip


def test_a_case_seen_late_still_moves_to_development():
    entries = [entry(n, part="test") for n in range(1, 6)]
    entries[0] = entry(1, part="dev")
    controls = [{"cite": "905 U.S. 1", "name": "Gamma v. Delta", "overruled": "old5"},
                {"cite": "902 U.S. 1", "name": "Eta v. Theta", "overruled": "old2"}]  # fmt: skip
    texts = ["as in Old4 v. Case", "see Gamma v. Delta"]
    divided = divide_again(entries, controls, {"803 U.S. 1"}, texts)
    assert [e.case_id for e in divided if e.part == "dev"] == ["old1", "old3", "old4", "old5"]


def test_the_repository_gets_a_fingerprint_and_no_test_case(tmp_path):
    sealed, public = tmp_path / "sealed", tmp_path / "public"
    sealed.mkdir()
    found = [{"cite": "801 U.S. 1", "name": "Secret v. Case", "label": "overruled", "group": "g1",
              "part": "test"},
             {"cite": "802 U.S. 1", "name": "Open v. Case", "label": "control", "group": "g2",
              "part": "dev"}]  # fmt: skip
    seal = write(found, sealed, public, {"excluded": 0})
    everything_public = "".join(p.read_text() for p in public.iterdir())
    assert "Open v. Case" in everything_public and "Secret" not in everything_public
    assert (
        seal["test"]["sha256"] == hashlib.sha256((sealed / "test.jsonl").read_bytes()).hexdigest()
    )
    assert json.loads((public / "SEAL.json").read_text())["test"]["labels"] == {"overruled": 1}
