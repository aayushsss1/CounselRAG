import pytest

from counselrag.retrieve.words import citations, words


@pytest.mark.parametrize(
    "text",
    [
        "715 U.S. 483",
        "715 U. S. 483",
        "715 US 483",
        "715 u.s. 483",
        "715 U.S.,\n483",
        "715 U.S.483",
    ],
)
def test_all_ways_to_write_a_citation_are_one_word(text):
    assert words(f"See {text} (1954).") == ["see", "715us483", "715us", "1954"]


def test_other_reporters():
    assert words("6 Wheat. 204") == words("6 wheaton 204") == words("19 U.S. 204")
    assert words("88 S. Ct. 12") == words("88 Sup. Ct. 12") == ["88sct12", "88sct"]
    assert words("35 L. Ed. 2d 147") == ["35led2d147", "35led2d"]


@pytest.mark.parametrize("text", ["19 U.S. (6 Wheat.) 204", "19 U. S. (6 Wheaton), 204"])
def test_an_old_reporter_in_brackets_is_part_of_the_citation(text):
    assert words(text) == words("19 U.S. 204")


def test_a_later_mention_shares_the_volume():
    assert "715us" in words("Alpha, 715 U. S., at 495") and "715us" in words("715 U. S. ___")


def test_numbers_that_are_not_citations_stay():
    assert words("No. 91 Cr. 123") == ["no", "91", "cr", "123"]
    assert words("5 and 715 U.S. 483")[0] == "5"


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("O'Brien", "O’BRIEN"),
        ("N. L. R. B. v. Alpha", "NLRB v. ALPHA"),
        ("NLRB v. Alpha", "NATIONAL LABOR RELATIONS BOARD v. ALPHA"),
        ("U.S. v. Peña", "United States versus Pena".replace("versus", "v.")),
        ("Alpha Mfg. Co.", "ALPHA MANUFACTURING COMPANY"),
        ("Bd. of Educ", "Board of Educ"),
        ("the state's searches", "state search"),
        ("co-operation", "coöperation"),
        ("Alpha v. B. F. Beta", "Alpha v. B.F. Beta"),
        ("St. Alpha R. Co.", "SAINT ALPHA R. CO."),
        ("Alpha Life Ins. Co.", "ALPHA LIFE INS. CO."),
        ("Alpha Cab Co.", "ALPHA CAB CO."),
        ("Sec. 5", "SEC. 5"),
    ],
)
def test_two_spellings_of_one_thing(a, b):
    assert words(a) == words(b)


def test_us_is_not_the_united_states():
    assert words("before us") == ["befor", "us"]


def test_only_full_citations_of_this_court_count_as_citations():
    text = "Alpha, 715 U. S. 10; Beta, 6 Wheat. 204; 715 U. S., at 12; 12 F. 2d 34; No. 7"
    assert citations(text) == {"715us10", "19us204"}
