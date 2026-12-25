import random

from counselrag.evals.balance import LIMIT, accuracy, features


def rows(difference, n=150):
    rng = random.Random(1)
    return [
        ([rng.gauss(difference * label, 1), rng.gauss(0, 1)], bool(label), f"g{i}")
        for i in range(n)
        for label in (0, 1)
    ]


def test_a_real_difference_is_noticed_and_noise_is_not():
    assert accuracy(rows(2)) > 0.75
    assert abs(accuracy(rows(0)) - 0.5) < 0.08
    assert 0.5 < LIMIT < 0.6


def test_every_feature_is_a_number_and_only_the_name_is_text():
    found = features("United States v. Alpha Co.", 1950, "3", 2, 3, 9000, 4, 9)
    assert all(isinstance(x, (int, float)) for x in found)
    assert found != features("In re Alpha", 1950, "3", 2, 3, 9000, 4, 9)
