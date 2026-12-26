from counselrag.evals.held_out import held_out

KEY = [
    {"part": "dev", "case_id": "d1", "cite": "701 U.S. 1", "by": ["d2"]},
    {"part": "test", "case_id": "t1", "cite": "702 U.S. 2", "by": ["t2"]},
]
CONTROLS = [
    {"control": "703 U.S. 3", "overruled": "701 U.S. 1"},
    {"control": "704 U.S. 4", "overruled": "702 U.S. 2"},
]
CASES = {
    "d1": ["701 U.S. 1"], "t1": ["702 U.S. 2"], "c1": ["703 U.S. 3"], "c2": ["704 U.S. 4"],
}  # fmt: skip


def test_the_test_part_and_its_controls_are_held_out_and_nothing_else():
    found = held_out(KEY, CONTROLS, CASES)
    assert {"t1", "t2", "c2"} <= found
    assert not found & {"d1", "d2", "c1", "701 U.S. 1", "703 U.S. 3"}
