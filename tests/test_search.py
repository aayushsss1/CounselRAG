"""Text search on a few invented decisions, with stand-ins for the two models."""

import sys
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from counselrag.ingest.build import OPINION_SCHEMA
from counselrag.retrieve import check_search, keywords, vectors
from counselrag.retrieve.keywords import Keywords
from counselrag.retrieve.search import Rules, Search, merge
from counselrag.retrieve.store import Passages, write_passages
from counselrag.retrieve.vectors import Vectors

FILLER = "The parties argued other matters at length, and we leave them for another day. " * 12
CASES = [
    ("a", "ALPHA v. BETA", date(1950, 5, 1), "701 U.S. 10"),
    ("b", "GAMMA CO. v. NATIONAL LABOR RELATIONS BOARD", date(1960, 5, 1), "702 U.S. 20"),
    ("c", "DELTA v. EPSILON", date(1970, 5, 1), "703 U.S. 30"),
    ("d", "ZETA v. ETA", date(1980, 5, 1), "704 U.S. 40"),
]
OPINIONS = [
    ("a/0", "a", "majority", f"A ferry needs a licence.\n{FILLER}\n" * 6),
    ("a/1", "a", "dissent", "I dissent. A ferry is a boat like any other."),
    ("b/0", "b", "majority", "A union may picket. See Alpha v. Beta, 701 U. S. 10."),
    ("c/0", "c", "combined_unsplit", "In Alpha, 701 U. S., at 12, we spoke of ferries “once”."),
    ("d/0", "d", "plurality", "Ships need a permit. We follow Alpha v. Beta, 701 U.S. 10 (1950)."),
]


class Embedder:
    """Knows that ships are ferries and permits are licences, which keyword search does not."""

    id = "stand-in 1"
    topics = [("ferry", "ferries", "ship", "boat"), ("licence", "permit"), ("union", "picket")]

    def passages(self, texts):
        found = [[any(w in t.lower() for w in words) for words in self.topics] for t in texts]
        found = np.array(found, np.float32) + 0.01
        return found / np.linalg.norm(found, axis=1, keepdims=True)

    def query(self, text):
        return self.passages([text])[0]


class Reranker:
    """Prefers short passages, so that its effect is easy to see."""

    def scores(self, query, passages):
        return -np.array([len(p) for p in passages], float)


class Fixed:
    """A search that always finds the same passages."""

    def __init__(self, passages, *ids):
        self.rows = [passages.ids.index(i) for i in ids]

    def search(self, query, allowed, n):
        return self.rows


@pytest.fixture
def data(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    cases = [
        {"scdb_id": i, "name": name, "decided": day, "us_cite": cite, "sct_cite": "",
         "citations": [] if i == "d" else [cite]}  # as in the real table, where some lack their own
        for i, name, day, cite in CASES
    ]  # fmt: skip
    opinions = [
        {"opinion_id": i, "scdb_id": case, "type": kind, "author": "", "text": text,
         "text_version": 2}
        for i, case, kind, text in OPINIONS
    ]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(cases), clean / "cases.parquet")
    pq.write_table(pa.Table.from_pylist(opinions, OPINION_SCHEMA), clean / "opinions.parquet")
    write_passages(tmp_path, workers=1)
    return tmp_path


@pytest.fixture
def passages(data):
    found = Passages(data)
    keywords.build(found)
    list(vectors.build(found, "stand-in", Embedder()))
    return found


@pytest.fixture
def search(passages):
    return Search(passages, Keywords.load(passages), Vectors.load(passages, "stand-in", Embedder()))


def names(found):
    return [p.case_name.split()[0] for p in found]


def test_passages_are_exact_pieces_of_one_opinion(data):
    table = pq.read_table(data / "passages" / "passages.parquet").to_pylist()
    texts = {i: text for i, _, _, text in OPINIONS}
    assert len(table) > len(OPINIONS)
    for row, shown in zip(table, Passages(data).texts(range(len(table))), strict=True):
        assert shown == texts[row["opinion_id"]][row["start"] : row["end"]] != ""


def test_an_answer_says_where_it_comes_from(search):
    found = search.search_passages("May a union picket?")[0]
    assert (found.case_name, found.citation) == (CASES[1][1], "702 U.S. 20")
    assert (found.passage_id, found.decided) == ("b/0/0", date(1960, 5, 1))
    assert (found.opinion_type, found.text) == ("opinion of the Court", OPINIONS[2][3])


def test_an_unclear_opinion_type_is_not_guessed(search):
    found = search.search_passages("ferry", case_ids=["c"])
    assert [p.opinion_type for p in found] == ["opinion type unknown"]


def test_a_named_decision_does_not_fill_the_answer(search):
    """It is found, and so are the decisions that cite it."""
    found = names(search.search_passages("Alpha v. Beta, 701 U.S. 10"))
    assert len(found) == 4 and found.count("ALPHA") == 2


def test_case_ids_keep_to_those_decisions(search):
    assert names(search.search_passages("licence for a ferry", case_ids=["a"])) == ["ALPHA"] * 4
    assert search.search_passages("licence for a ferry", case_ids=[]) == []
    assert search.search_passages("licence for a ferry", case_ids=["unheard of"]) == []


def test_one_case_id_can_be_plain_text(search):
    assert names(search.search_passages("licence for a ferry", case_ids="a")) == ["ALPHA"] * 4
    assert search.search_passages("licence for a ferry", case_ids="ab") == []  # not "a" and "b"


@pytest.mark.parametrize("before", [date(1970, 5, 1), "1970-05-01", "19700501", "1970", 1970])
def test_before_never_lets_a_later_decision_through(search, before):
    for query in ("Zeta v. Eta, 704 U.S. 40", "Delta v. Epsilon", "ferry", "permit for ships"):
        found = search.search_passages(query, before=before)
        assert found and all(p.decided < date(1970, 5, 1) for p in found)
    assert search.search_passages("ferry", case_ids=["d"], before=before) == []


@pytest.mark.parametrize("before", ["", "today", "1970-13-01", "May 1970", 197, 1970.5, True])
def test_a_date_limit_that_makes_no_sense_is_refused(search, before):
    """If it were ignored, later decisions would slip in without a word."""
    with pytest.raises(ValueError, match="before"):
        search.search_passages("ferry", before=before)


def test_a_decision_is_found_by_a_citation_that_only_scdb_has(passages):
    by_word, by_meaning = Keywords.load(passages), Vectors.load(passages, "stand-in", Embedder())
    for search in (Search(passages, by_word), Search(passages, vectors=by_meaning)):
        assert names(search.search_passages("a ferry, 704 U.S. 40"))[0] == "ZETA"


def test_each_part_works_alone(passages):
    by_word = Search(passages, Keywords.load(passages))
    by_meaning = Search(passages, vectors=Vectors.load(passages, "stand-in", Embedder()))
    question = "licence for a boat"  # one decision says only "permit" and "ships"
    assert "ZETA" not in names(by_word.search_passages(question, before="1981"))
    assert "ZETA" in names(by_meaning.search_passages(question, before="1981"))


def test_a_passage_that_only_vectors_find_can_win(passages):
    """Keywords alone fill all four places here, and the reranker prefers the fifth passage."""
    by_word = Fixed(passages, "a/0/0", "a/0/1", "c/0/0", "d/0/0")
    by_meaning = Fixed(passages, "b/0/0")
    question = "May workers strike?"
    assert "GAMMA" not in names(Search(passages, by_word).search_passages(question))
    found = Search(passages, by_word, by_meaning, Reranker()).search_passages(question)
    assert names(found)[0] == "GAMMA"


def test_the_reranker_changes_the_order(passages):
    by_meaning = Vectors.load(passages, "stand-in", Embedder())
    alone = Rules(first_order=False)
    plain, reranked = (
        Search(passages, None, by_meaning, reranker, alone).search_passages("a permit for ships")
        for reranker in (None, Reranker())
    )
    assert plain[0].text != OPINIONS[1][3] == reranked[0].text


def test_a_cited_decision_comes_before_one_that_the_reranker_prefers(passages):
    by_meaning = Vectors.load(passages, "stand-in", Embedder())
    plain, corrected = (
        Search(passages, vectors=by_meaning, reranker=Reranker(), rules=Rules(citations_first=on))
        for on in (False, True)
    )
    question = "a ferry, 703 U.S. 30"
    assert names(plain.search_passages(question))[0] == "ALPHA"
    assert names(corrected.search_passages(question))[0] == "DELTA"


def test_the_reranker_can_read_whose_passage_it_is(passages):
    rows = Fixed(passages, "b/0/0", "c/0/0")
    asked = []

    class Listening(Reranker):
        def scores(self, query, passages):
            asked.append(passages)
            return super().scores(query, passages)

    for headings in (False, True):
        rules = Rules(headings=headings)
        Search(passages, rows, None, Listening(), rules).search_passages("a union")
    assert asked[0] == [OPINIONS[2][3], OPINIONS[3][3]]
    assert asked[1][0].startswith("Gamma Co. v. National Labor Relations Board, 702 U.S. 20 (1960)")
    assert asked[1][0].endswith(OPINIONS[2][3])


def test_a_question_without_known_words_has_no_keyword_answer(passages):
    alone = Search(passages, Keywords.load(passages))
    assert alone.search_passages("") == alone.search_passages("xyzzy the of") == []


def test_keywords_can_be_checked_without_the_model_packages(passages, data, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    asked = "check_search --keywords-only --each 5 --rules one --rules no-limit citations-anywhere"
    monkeypatch.setattr(sys, "argv", [*asked.split(), "--data", str(data)])
    check_search.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"keywords, {len(passages)} passages"
    assert [line.split(" itself")[0].strip() for line in lines[1:]] == [
        "keywords", "one", "no-limit citations-anywhere",
    ]  # fmt: skip
    assert all("itself 1.000" in line for line in lines[1:])


def test_merging_rewards_agreement():
    assert merge([[1, 2, 3], [4, 2, 5]]) == [2, 1, 4, 3, 5]


def test_embedding_can_stop_and_continue(data, monkeypatch):
    monkeypatch.setattr(vectors, "PART", 3)
    passages, embedder = Passages(data), Embedder()
    run = vectors.build(passages, "stand-in", embedder)
    assert next(run) == 3
    run.close()
    with pytest.raises(ValueError, match="so far"):
        Vectors.load(passages, "stand-in", embedder)

    asked = []
    monkeypatch.setattr(
        embedder, "passages", lambda texts: asked.extend(texts) or Embedder().passages(texts)
    )
    assert list(vectors.build(passages, "stand-in", embedder))[-1] == len(passages)
    assert len(asked) == len(passages) - 3
    Vectors.load(passages, "stand-in", embedder)


def test_an_index_of_other_passages_is_refused(passages, data):
    texts = data / "clean" / "opinions.parquet"
    pq.write_table(pq.read_table(texts).slice(1), texts)
    write_passages(data, workers=1)
    with pytest.raises(ValueError, match="other passages"):
        Keywords.load(Passages(data))
    with pytest.raises(ValueError, match="other passages"):
        next(vectors.build(Passages(data), "stand-in", Embedder()))


def test_an_index_made_with_other_names_is_refused(passages, data):
    """The indexes hold the names and citations too, not only the passages."""
    cases = data / "clean" / "cases.parquet"
    rows = pq.read_table(cases).to_pylist()
    pq.write_table(pa.Table.from_pylist([{**row, "name": "NEW v. NAME"} for row in rows]), cases)
    with pytest.raises(ValueError, match="other passages"):
        Keywords.load(Passages(data))


def test_passages_of_an_older_text_are_refused(data):
    texts = data / "clean" / "opinions.parquet"
    table = pq.read_table(texts).drop_columns("text_version")
    newer = pa.array([3] * len(table), pa.int32())
    pq.write_table(table.append_column("text_version", newer), texts)
    with pytest.raises(ValueError, match="Build it again"):
        Passages(data)
