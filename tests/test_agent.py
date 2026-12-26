"""The loop, the tools and their limits, with a model that follows a script and a small graph."""

import json
from datetime import date

import pytest
from test_graph_store import LATER, OWN, load, write

from counselrag.agent import loop
from counselrag.agent.lookup import lookup
from counselrag.agent.models import Call, Local, Reply
from counselrag.agent.toolbox import CALLS, CONDITIONS, ROOM, Read, Toolbox
from counselrag.graph.tools import GraphTools
from counselrag.retrieve.search import Found

ANSWER = {
    "explanation": "It says so.", "status": "overruled_in_part", "overruled_by": "Beta v. Alpha",
    "overruled_by_citation": "790 U.S. 5", "year": 1930, "citations": ["790 U.S. 5"],
}  # fmt: skip
QUESTION = "As of July 31, 2020: Has the Court overruled Alpha v. Beta, 763 U.S. 537 (1900)?"


class Script:
    """A model that makes the given calls, a list for each turn, and then answers."""

    settings = {"model": "script"}

    def __init__(self, *turns, answer=ANSWER):
        self.turns, self.answer, self.seen = list(turns), answer, []

    def reply(self, messages, tools=(), schema=None):
        self.seen.append((list(messages), [x["name"] for x in tools], schema))
        if schema:
            text = self.answer if isinstance(self.answer, str) else json.dumps(self.answer)
            return Reply(text, message={"role": "assistant", "content": text})
        calls = [Call(*x) for x in (self.turns.pop(0) if self.turns else [])]
        return Reply("", calls, message={"role": "assistant", "content": ""})


class Search:
    def __init__(self, length=100):
        self.asked, self.length = [], length

    def search_passages(self, query, case_ids=None, before=None, most=4):
        self.asked.append((query, case_ids, before))
        text = "Alpha is overruled. ".ljust(self.length, ".")
        found = ("a", "ALPHA v. BETA", "763 U.S. 537", date(1900, 3, 1), "opinion of the Court")
        return [Found(f"a/0/{n}", *found, f"{n} {text}") for n in range(most)]


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    write(data, [OWN, LATER])
    return GraphTools(load(data))


def ask(model, graph, condition="graph", search=None):
    return loop.answer(
        QUESTION, "The rules.", condition, model, Toolbox(condition, graph, search or Search())
    )


def test_a_question_from_the_first_call_to_the_answer(graph):
    model = Script(
        [("find_case", {"names_or_citations": ["763 U.S. 537"]})],
        [("overruling_records", {"case_ids": ["a"], "as_of": "2020-07-31"})],
    )
    run = ask(model, graph)
    assert run.answer == ANSWER and run.calls == 2
    assert {"a", "e"} <= set(run.case_ids)
    assert run.characters == sum(len(x["found"]) for x in run.steps)
    assert "overruled" in run.steps[1]["found"]
    messages, tools, schema = model.seen[-1]
    assert schema == loop.OVERRULING and tools == []
    assert [x["role"] for x in messages[:4]] == ["system", "user", "assistant", "tool"]
    assert "The rules." in messages[0]["content"] and messages[1]["content"] == QUESTION


def test_the_conditions_differ_only_in_their_tools(graph):
    prompts = set()
    for condition, names in CONDITIONS.items():
        model = Script([])
        ask(model, graph, condition)
        messages, tools, _ = model.seen[0]
        assert sorted(tools) == sorted(names)
        prompts.add(messages[0]["content"])
    assert len(prompts) == 1


def test_six_calls_and_no_more(graph):
    call = ("find_case", {"names_or_citations": ["763 U.S. 537"]})
    run = ask(Script([call] * 4, [call] * 4, [call]), graph)
    assert run.calls == CALLS and len(run.steps) == 8
    assert "No tool calls are left" in run.steps[-1]["found"]
    assert len(run.replies) == 3  # two turns and the answer


def test_nobody_reads_more_than_the_limit(graph):
    calls = [[("search_passages", {"query": "x"})]] * CALLS
    run = ask(Script(*calls), graph, "text", Search(length=2000))
    assert ROOM - 2300 < run.characters <= ROOM
    assert "results left out" in "".join(x["found"] for x in run.steps)
    read = Read(characters=ROOM - 10)
    found = Toolbox("text", graph, Search()).call("search_passages", {"query": "x"}, read)
    assert "Answer now" in found and read.characters == ROOM - 10


@pytest.mark.parametrize(
    ("name", "arguments", "says"),
    [
        ("overruling_records", {"case_ids": ["a"]}, "There is no tool"),
        ("search_passages", {}, "needs 'query'"),
        ("search_passages", {"query": "x", "year": 1950}, "no argument 'year'"),
        ("search_passages", {"query": "x", "before": "May 1954"}, "such as 1954-05-17"),
        ("citing_cases", {"case_ids": ["a"], "opinion_type": "joke"}, "opinion_type must be"),
        ("citing_cases", {"case_ids": ["nobody"]}, "No case has this id"),
    ],
)
def test_mistakes_are_explained_to_the_model_and_count(graph, name, arguments, says):
    read = Read()
    assert says in Toolbox("citations", graph, Search()).call(name, arguments, read)
    assert read.calls == 1


def test_arguments_that_small_models_get_nearly_right(graph):
    search = Search()
    box = Toolbox("text", graph, search)
    box.call("search_passages", {"query": "x", "case_ids": "a", "before": "1950-01-01"}, Read())
    box.call("search_passages", {"query": "x", "case_ids": [], "before": ""}, Read())
    assert search.asked == [("x", ["a"], date(1950, 1, 1)), ("x", None, None)]


def test_only_conditions_with_records_have_notes_on_passages(graph):
    for condition in CONDITIONS:
        text = Toolbox(condition, graph, Search()).call("search_passages", {"query": "x"}, Read())
        noted = "Overruled in part by BETA v. ALPHA, 790 U.S. 5, on 1930-03-01." in text
        assert noted == (condition in ("list", "graph"))


def test_an_empty_record_does_not_pass_for_an_answer(graph):
    box = Toolbox("list", graph, Search())
    assert "records are incomplete" in box.call("overruling_records", {"case_ids": ["b"]}, Read())
    assert "incomplete" not in box.call("overruling_records", {"case_ids": ["a"]}, Read())


def test_without_tools(graph):
    model = Script()
    run = loop.answer(QUESTION, "The rules.", "closed", model)
    assert run.answer == ANSWER and run.calls == run.characters == 0 and len(model.seen) == 1
    run = ask(model, graph, "single", Search(length=1500))
    assert 0 < run.characters <= ROOM and run.calls == 0 and run.case_ids == ["a"]
    assert "Passages:" in model.seen[-1][0][1]["content"]
    with pytest.raises(ValueError, match="wrong tools"):
        loop.answer(QUESTION, "", "graph", model)


@pytest.mark.parametrize("text", ["", "{", "[]", '{"status": "overruled"}', {"status": "maybe"}])
def test_an_answer_in_the_wrong_form_is_no_answer(graph, text):
    answer = ANSWER | text if isinstance(text, dict) else text
    assert ask(Script(answer=answer), graph).answer is None


def test_the_local_model_does_not_think_before_its_final_answer(monkeypatch):
    sent = []

    def post(self, body):
        sent.append(body)
        function = {"name": "find_case", "arguments": {"names_or_citations": ["x"]}}
        return {
            "message": {"content": "", "thinking": "Hm.", "tool_calls": [{"function": function}]},
            "prompt_eval_count": 5, "eval_count": 7, "done_reason": "length",
        }  # fmt: skip

    monkeypatch.setattr(Local, "_post", post)
    model = Local("small", think=True)
    reply = model.reply([{"role": "user", "content": "x"}], [{"name": "find_case"}])
    assert reply.calls == [Call("find_case", {"names_or_citations": ["x"]})]
    assert (reply.read, reply.written, reply.cut_off) == (5, 7, True)
    model.reply([], schema={"type": "object"})
    assert [x["think"] for x in sent] == [True, False]
    assert "tools" in sent[0] and sent[1]["format"] == {"type": "object"}


def test_the_lookup_without_a_model(graph):
    def status(text):
        found = lookup(text, graph, Search())
        return found["status"], found["overruled_by_citation"], found["year"]

    assert status(QUESTION) == ("overruled_in_part", "790 U.S. 5", 1930)
    assert status(QUESTION.replace("2020", "1925")) == ("no_overruling_found", None, None)
    assert status(QUESTION.replace("2020", "2024")) == ("cannot_determine", None, None)
    assert status(QUESTION.replace("763 U.S. 537", "763 U.S. 9"))[0] == "cannot_determine"
    described = 'As of July 31, 2020: Has the Court overruled a decision summed up as "x"?'
    assert status(described)[0] == "overruled_in_part"
