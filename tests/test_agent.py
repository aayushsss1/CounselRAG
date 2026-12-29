"""The loop, the tools and their limits, with a model that follows a script and a small graph."""

import http.client
import io
import json
import urllib.error
from datetime import date

import pytest
from test_graph_store import LATER, OWN, UNNAMED, load, write

from counselrag.agent import loop
from counselrag.agent.lookup import lookup
from counselrag.agent.models import Call, Local, NoReply, Reply
from counselrag.agent.toolbox import CALLS, CONDITIONS, ROOM, Read, Toolbox
from counselrag.graph.store import HIDDEN
from counselrag.graph.tools import GraphTools
from counselrag.retrieve.search import Found

ANSWER = {
    "explanation": "It says so.", "status": "overruled_in_part", "overruled_by": "Beta v. Alpha",
    "overruled_by_citation": "790 U.S. 5", "year": 1930, "citations": ["790 U.S. 5"],
}  # fmt: skip
QUESTION = "As of July 31, 2020: Has the Court overruled Alpha v. Beta, 763 U.S. 537 (1900)?"


MODELS = {"models": [{"name": "small", "digest": "0123456789abcdef"}]}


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
    assert len(run.replies) == 4  # two turns, one without tools, and the answer
    assert run.calls == CALLS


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
    box.call("search_passages", {"query": "x", "case_ids": '["a", "b"]'}, Read())
    box.call("search_passages", {"query": "x", "case_ids": "[]"}, Read())
    assert search.asked == [
        ("x", ["a"], date(1950, 1, 1)), ("x", None, None), ("x", ["a", "b"], None),
        ("x", None, None),
    ]  # fmt: skip


def test_only_conditions_with_records_have_notes_on_passages(graph):
    for condition in CONDITIONS:
        text = Toolbox(condition, graph, Search()).call("search_passages", {"query": "x"}, Read())
        noted = "Overruled in part by BETA v. ALPHA, 790 U.S. 5, on 1930-03-01." in text
        assert noted == (condition in ("list", "graph"))


def test_an_empty_record_does_not_pass_for_an_answer(graph):
    box = Toolbox("list", graph, Search())
    assert "records are incomplete" in box.call("overruling_records", {"case_ids": ["b"]}, Read())
    assert "incomplete" not in box.call("overruling_records", {"case_ids": ["a"]}, Read())


def test_a_record_says_plainly_what_it_means(tmp_path):
    vague = LATER | {"evidence": HIDDEN, "scope": "unclear", "extractor": "test-2"}
    write(tmp_path, [vague, UNNAMED])
    box = Toolbox("graph", GraphTools(load(tmp_path)), Search())
    [named] = json.loads(box.call("overruling_records", {"case_ids": ["a"]}, Read()))
    assert "is a decision that overruled this case" in named["notes"][0]
    [evidence] = named["results"][0]["evidence"]
    # Nothing that a model could take for a doubt, and no placeholder in place of the passage.
    assert not {"scope", "confidence", "text"} & evidence.keys()
    assert "scope" not in named["results"][0]
    # If no passage names the decision that did it, the note would be wrong.
    text = box.call("overruling_records", {"case_ids": ["b"]}, Read())
    assert "is a decision that overruled" not in text and "since overruled" in text


def test_without_tools(graph):
    model = Script()
    run = loop.answer(QUESTION, "The rules.", "closed", model)
    assert run.answer == ANSWER and run.calls == run.characters == 0
    # A turn to think, as in the conditions with tools, and then the answer.
    assert [schema for *_, schema in model.seen] == [None, loop.OVERRULING]
    run = ask(model, graph, "single", Search(length=1500))
    assert 0 < run.characters <= ROOM and run.calls == 0 and run.case_ids == ["a"]
    assert "Passages:" in model.seen[-1][0][1]["content"]
    with pytest.raises(ValueError, match="wrong tools"):
        loop.answer(QUESTION, "", "graph", model)


@pytest.mark.parametrize(
    "text",
    [
        "", "{", "[]", '{"status": "overruled"}', {"status": "maybe"}, {"citations": None},
        {"citations": [1]}, {"overruled_by_citation": ["790 U.S. 5"]}, {"year": "1930"},
        {"year": True},
    ],
)  # fmt: skip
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
    monkeypatch.setattr(Local, "_get", lambda self, path: MODELS)
    model = Local("small", think=True)
    reply = model.reply([{"role": "user", "content": "x"}], [{"name": "find_case"}])
    assert reply.calls == [Call("find_case", {"names_or_citations": ["x"]})]
    assert (reply.read, reply.written, reply.cut_off) == (5, 7, True)
    model.reply([], schema={"type": "object"})
    assert [x["think"] for x in sent] == [True, False]
    assert "tools" in sent[0] and sent[1]["format"] == {"type": "object"}
    assert model.settings["digest"] == "0123456789ab"
    with pytest.raises(NoReply, match="do not fit into the window"):
        Local("small", window=12).reply([])


def streamed(*pieces):
    """What Ollama sends: a line of JSON for every piece of a reply."""
    return io.BytesIO(b"".join(json.dumps(x).encode() + b"\n" for x in pieces))


def piece(name=None, **message):
    if name:
        message["tool_calls"] = [{"id": "1", "function": {"name": name, "arguments": {"a": 1}}}]
    return {"message": {"role": "assistant", "content": "", **message}, "done": False}


END = piece() | {"done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 7}
BAD = {"error": "expected element type <function> but have <parameter>"}


def small(monkeypatch, open_url):
    """A local model whose server answers with ``open_url``, and the pauses that it made."""
    waited = []
    monkeypatch.setattr(Local, "_get", lambda self, path: MODELS)
    monkeypatch.setattr("time.sleep", waited.append)
    monkeypatch.setattr("urllib.request.urlopen", open_url)
    return Local("small"), waited


def test_a_reply_is_put_together_from_its_pieces(monkeypatch):
    pieces = [
        piece(thinking="H"),
        piece(thinking="m."),
        piece(content="I "),
        piece(content="look."),
    ]
    sent = streamed(*pieces, piece("find_case"), piece("search_passages"), END)
    model, _ = small(monkeypatch, lambda request, timeout: sent)
    reply = model.reply([], [{"name": "find_case"}])
    assert (reply.text, reply.thinking) == ("I look.", "Hm.")
    assert reply.calls == [Call("find_case", {"a": 1}), Call("search_passages", {"a": 1})]
    assert (reply.read, reply.written, reply.cut_off) == (5, 7, False)
    assert reply.message["role"] == "assistant" and reply.message["content"] == "I look."
    assert len(reply.message["tool_calls"]) == 2


def test_a_call_that_cannot_be_read_does_not_take_the_others_with_it(monkeypatch):
    sent = streamed(piece("find_case"), BAD)
    model, waited = small(monkeypatch, lambda request, timeout: sent)
    reply = model.reply([], [{"name": "find_case"}])
    assert reply.calls == [Call("find_case", {"a": 1}), Call("", {})]
    assert len(reply.message["tool_calls"]) == 1 and not waited


@pytest.mark.parametrize(
    "error",
    [
        BAD["error"],
        "XML syntax error on line 6: unexpected EOF",
        "EOF",  # an empty call, or one without any tags
        'llama-server returned invalid tool call arguments for "find_case": unexpected end',
        "The model produced output that does not match the expected Granite format",
    ],
)
def test_a_first_call_that_cannot_be_read(monkeypatch, error):
    """Then nothing was sent yet, and the server can still answer with an error code."""

    def refuse(request, timeout):
        said = streamed({"error": error})
        raise urllib.error.HTTPError("", 500, "Internal Server Error", {}, said)

    model, waited = small(monkeypatch, refuse)
    reply = model.reply([], [{"name": "find_case"}])
    assert reply.calls == [Call("", {})] and "tool_calls" not in reply.message and not waited


@pytest.mark.parametrize(
    ("pieces", "says"),
    [
        ([piece("find_case"), {"error": "model runner has stopped"}], "stopped"),
        ([piece("find_case"), {"error": 'Post "http://127.0.0.1:1/completion": EOF'}], "Post"),
        ([piece("find_case"), {"error": ""}], "without a reason"),
        ([piece()], "end"),
    ],
)
def test_a_server_that_fails_in_the_middle_is_asked_again(monkeypatch, pieces, says):
    model, waited = small(monkeypatch, lambda request, timeout: streamed(*pieces))
    with pytest.raises(NoReply, match=says):
        model.reply([])
    assert len(waited) == 2


def test_a_call_that_cannot_be_read_counts_and_is_explained(graph):
    run = ask(Script([("find_case", {"names_or_citations": ["763 U.S. 537"]}), ("", {})]), graph)
    assert run.calls == 2 and run.answer == ANSWER
    assert "could not be read" in run.steps[1]["found"]


def test_a_model_that_fails_is_asked_again_and_then_given_up(monkeypatch):
    asked = []

    def fail(request, timeout):
        asked.append(request)
        raise http.client.RemoteDisconnected() if len(asked) == 1 else TimeoutError("too slow")

    monkeypatch.setattr(Local, "_get", lambda self, path: MODELS)
    waited = []
    monkeypatch.setattr("time.sleep", waited.append)
    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(NoReply, match="too slow"):
        Local("small").reply([])
    assert len(asked) == 3 and len(waited) == 2


def test_a_wrong_request_is_not_the_fault_of_the_model(monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.HTTPError("", 404, "not found", {}, None)

    monkeypatch.setattr(Local, "_get", lambda self, path: MODELS)
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(urllib.error.HTTPError):
        Local("small").reply([])
    with pytest.raises(ValueError, match="no model 'smal', only small"):
        Local("smal")


def test_what_was_read_is_kept_when_the_server_fails(graph):
    class Failing(Script):
        def reply(self, messages, tools=(), schema=None):
            if schema:
                raise NoReply("gone")
            return super().reply(messages, tools, schema)

    model = Failing([("find_case", {"names_or_citations": ["763 U.S. 537"]})])
    run = loop.answer(QUESTION, "", "graph", model, Toolbox("graph", graph, Search()))
    assert (run.answer, run.error, run.calls) == (None, "gone", 1)
    assert run.case_ids and len(run.replies) == 2


def test_the_lookup_without_a_model(graph):
    def status(text):
        found = lookup(text, graph, Search())
        return found["status"], found["overruled_by_citation"], found["year"]

    assert status(QUESTION) == ("overruled_in_part", "790 U.S. 5", 1930)
    assert status(QUESTION.replace("2020", "1925")) == ("no_overruling_found", None, None)
    assert status(QUESTION.replace("2020", "2024")) == ("cannot_determine", None, None)
    # An invented case: neither the page nor the two names together are known.
    invented = QUESTION.replace("Alpha v. Beta, 763 U.S. 537", "Alpha v. Sigma, 763 U.S. 9")
    assert status(invented)[0] == "cannot_determine"
    premise = (
        "As of July 31, 2020: Gamma v. Delta Co., 770 U.S. 10 (1910), overruled "
        "Alpha v. Beta, 763 U.S. 537 (1900). Is that correct?"
    )
    assert status(premise) == ("overruled_in_part", "790 U.S. 5", 1930)
    parallel = QUESTION.replace("763 U.S. 537", "716 S. Ct. 1138")
    assert status(parallel) == ("overruled_in_part", "790 U.S. 5", 1930)


def test_the_lookup_searches_a_note_among_the_decisions_of_its_year(graph):
    search = Search()
    question = (
        "As of July 31, 2020: Has the U.S. Supreme Court overruled a decision of 1900 that a "
        'judge summed up as "holding that iota is fine", in whole or in part?'
    )
    assert lookup(question, graph, search)["status"] == "overruled_in_part"
    assert search.asked == [("holding that iota is fine", ["a"], None)]


def test_the_lookup_refuses_other_questions(graph):
    with pytest.raises(ValueError, match="only questions about overruling"):
        lookup("What did the Court do with the judgment in Alpha v. Beta?", graph, Search())


def test_errors_of_the_program_are_not_shown_to_the_model(graph):
    class Broken(Search):
        def search_passages(self, *_, **__):
            raise ValueError("shapes not aligned")

    with pytest.raises(ValueError, match="shapes"):
        Toolbox("text", graph, Broken()).call("search_passages", {"query": "x"}, Read())
