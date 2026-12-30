from itertools import product
import pytest
from research.continuing_ink import grade as g, check as r


def test_token_and_order_scores():
    for words in (
        "a man, and THE boy",
        "orange-painted door",
        "an apple's?",
        "Henri's the man…",
        "a",
        "",
    ):
        assert g.normal(words) == tuple(r.words(words))
    bank = [v for count in range(5) for v in product("XYZ", repeat=count)]
    for a in bank:
        for b in bank:
            assert g.common(a, b) == r.common(a, b)
    assert g.common("aabaa", "baaab") == 3


@pytest.mark.parametrize("reason", ["eos", "cap", "unavailable"])
def test_finished_and_independent_overlap(reason):
    item = dict(stop=reason, seconds=1.0, answer={"text": "Lion and a girl"})
    refs = ["a girl and the lion", "the girl"]
    tokens = list(map(g.normal, refs))
    input = dict(passage="Lion and a girl", question="Which girl?")
    f = g.credit(item, tokens, refs, input, set(), input, "clean")
    expected = r.grade(
        item, item["answer"]["text"], refs, input["passage"], input["question"], set()
    )
    assert all(f[k] == v for k, v in expected.items())
    assert f["f1"] == (1.0 if reason == "eos" else 0.0)
    assert f["lcs"] == (0.5 if reason == "eos" else 0.0)
    assert not f["exact"] and not f["literal"]
    item["answer"]["text"] = None
    assert not g.credit(item, tokens, refs, input, set(), input, "clean")["valid"]


def test_varying_story_lengths_and_decision():
    examples = []
    for i in range(7):
        for j in range(1, i + 2):
            data = {
                k: dict(f1=(i + j) / 40 + (k == "stream_continue") / 2.0)
                for k in g.METHODS
            }
            examples.append(dict(title=str(i), scores=data))
    original = g.pairs(examples)
    checked = r.intervals(
        [(None, q["title"], None, q["scores"]) for q in examples], original
    )
    assert checked[0] < 1e-12 and checked[1]
    d = dict(
        all=dict(
            contrasts=original, methods={"stream_continue": {"means": {"valid": 0.95}}}
        )
    )
    result = g.decide(dict(val=d, test=d))
    assert result["offer"]
    original["stream_continue-stream_restart"]["interval"][0] = 0.0
    assert not g.decide(dict(val=d, test=d))["offer"]
