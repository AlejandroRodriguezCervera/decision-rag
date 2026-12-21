import json

from decision_rag import run as runner
from decision_rag.data import Example, Passage, load_examples, save_examples
from decision_rag.deciders.base import Decision, parse_answer
from decision_rag.tasks import LAWS, listwise_request, routing_request


def example(id="q1", kind="answerable", ids=("a", "b")):
    ps = [Passage(i, f"title {i}", f"text {i}", i == "a") for i in ids]
    return Example(id, "boe", kind, "¿pregunta?", ps, 1, "ET", "q1")


class FakeDecider:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def decide(self, request):
        self.calls += 1
        (q,) = request["questions"].values()
        if q["type"] == "noul":
            p = 0.9 if request["state"]["passage"].endswith("a") else 0.2
            return Decision({"true": p, "false": 1 - p}, 10)
        n = len(q["criteria"])
        return Decision({k: 1 / n for k in q["criteria"]}, 20)


def test_round_trip(tmp_path):
    save_examples(tmp_path / "x.jsonl", [example()])
    assert load_examples(tmp_path / "x.jsonl") == [example()]


def test_requests_offer_a_way_out():
    (best,) = listwise_request(example())["questions"].values()
    assert list(best["criteria"]) == ["p1", "p2", "none"]
    (law,) = routing_request("x")["questions"].values()
    assert set(law["criteria"]) == {*LAWS, "none"}


def test_run_is_resumable_and_reuses_scored_passages(tmp_path, monkeypatch):
    fake = FakeDecider()
    monkeypatch.setattr(runner, "make", lambda name: fake)
    out = tmp_path / "r.jsonl"
    data = [example(), example("q1-removed", "gold_removed", ("b", "c"))]
    assert runner.run("fake", "pointwise", data, out) == 2
    assert fake.calls == 3  # "b" is shared by both variants of the question
    assert runner.run("fake", "pointwise", data, out) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["logits"][0] > 0 > rows[0]["logits"][1]
    assert rows[1]["tokens"] == 20


def test_routing_skips_counterfactuals(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "make", lambda name: FakeDecider())
    data = [example(), example("q1-removed", "gold_removed")]
    assert runner.run("fake", "routing", data, tmp_path / "r.jsonl") == 1


def test_parse_answer_normalises_yes_no():
    assert parse_answer({"noul": 0.75}) == {"true": 0.75, "false": 0.25}
    assert parse_answer({"choice": "a", "probabilities": {"a": 1.0}}) == {"a": 1.0}
