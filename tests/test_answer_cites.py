import pytest

from counselrag.evals.cites import find, places
from counselrag.evals.language import find as find_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Alpha v. Beta, 800 U. S. 1", "800 U.S. 1"),
        ("Alpha v. Beta, 800 U.S. (3 Wall.) 7", "800 U.S. 7"),
        ("Alpha v. Beta, 1 Dall. 9999", "1 U.S. 9999"),
        ("Alpha v. Beta, 1 Cranch, 9999", "5 U.S. 9999"),
        ("Alpha v. Beta, 1 Wheat. 9999", "14 U.S. 9999"),
        ("Alpha v. Beta, 1 Pet. 9999", "26 U.S. 9999"),
        ("Alpha v. Beta, 1 How. 9999", "42 U.S. 9999"),
        ("Alpha v. Beta, 1 Black, 9999", "66 U.S. 9999"),
        ("Alpha v. Beta, 1 Wall. 9999", "68 U.S. 9999"),
        ("Alpha v. Beta, 23 Wall. (U. S.) 9999", "90 U.S. 9999"),
        ("Alpha v. Beta, 1 Otto, 9999", "91 U.S. 9999"),
    ],
)
def test_old_and_new_forms_become_one_citation(text, expected):
    assert [c.cite for c in find(text)] == [expected]


@pytest.mark.parametrize(
    "text", ["25 Wall. 1", "5 How. Pr. 10", "3 Black 7", "Pet. for Cert. 12", "in 1850 Black men"]
)
def test_other_reporters_and_ordinary_words_are_not_citations(text):
    assert list(find(text)) == []


def test_overruling_language_is_found_near_an_old_citation():
    [passage] = find_language("Alpha v. Beta, 1 Wall. 9999, has been overruled.")
    assert passage.cite == "68 U.S. 9999"
    assert places("See 1 Wall. 9999 and 68 U.S. 9999.", "68 U.S. 9999") == [4, 21]
