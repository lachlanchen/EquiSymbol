import copy
import numpy as np
import pytest
from research.stream_camera import grade as g, verify as v


def test_independent_edit_and_localization():
    text = "rain rain!"
    labels = [{"text": "rain", "answer_start": 5}]
    ref = g.targets(text, labels)
    page = dict(boxes=[[i + 0.5, 0.5, 1, 1] for i in range(len(text))])
    event = dict(
        answer=dict(text="The rain!", sha="x"),
        stop="complete",
        boxes=[[5, 0, 10, 1]],
        word=None,
        seconds=0.5,
        previous=False,
    )
    for a, b, s in [(5, 10, 1), (4, 9, 1), (5, 8, 0), (0, 4, 0), (0, 9, 0)]:
        event["boxes"] = [[a, 0, b, 1], [a, 0, b, 1]]
        p = g.measure(event, page, dict(passage=text), ref, "stream", "a", None)
        assert p["physical"] == p["placed"] == s and p["exact"] == p["f1"] == 1
        assert v.one(text, labels, event, page).tolist() == [1.0, 1.0, s, 1.0]
    event["boxes"] = [[5, 0, 9, 1]]
    assert not g.measure(event, page, dict(passage=text), ref, "displaced", "a", None)[
        "physical"
    ]
    event["word"] = 3
    event["boxes"] = None
    assert (
        g.measure(event, page, dict(passage=text), ref, "stream", "a", None)["physical"]
        == 0
    )


def test_two_references_do_not_mix_answers_and_places():
    text = "rain sleet"
    labels = [{"answer_start": 0, "text": "rain"}, {"answer_start": 5, "text": "sleet"}]
    p = g.measure(
        dict(
            answer=dict(text="rain", sha="x"),
            stop="complete",
            boxes=[[5, 0, 10, 1]],
            word=None,
            seconds=0.5,
            previous=False,
        ),
        dict(boxes=[[i + 0.5, 0.5, 1, 1] for i in range(len(text))]),
        dict(passage=text),
        g.targets(text, labels),
        "typed",
        "a",
        None,
    )
    assert p["exact"] == p["placed"] == 1 and p["physical"] == 0
    assert g.targets("rain", [{"answer_start": 1, "text": "rain"}]) == [("rain", set())]


def test_boundaries_and_repeats():
    assert g.score("the, cat.", "Cat") == (True, 1.0)
    assert g.score("ice water ice", "ice cream") == (False, 0.4)
    assert g.score(None, "sleet") == (False, 0.0)
    assert g.errors(dict(text="Fullwidth１２"), "Full-width 1 2", None) == (0, 11)
    assert g.errors(None, "Åbc ", None) == (3, 3)


def test_clusters_keep_both_screens_and_questions():
    rng = np.random.default_rng(12)

    def item():
        return {k: int(rng.integers(2)) if k != "f1" else rng.random() for k in g.KEYS}

    def record(label):
        return dict(
            corpus=label.split("-")[0],
            cluster=label,
            modes={
                name: {arm: dict(answers=[item(), item()]) for arm in g.ARMS}
                for name in g.DEVICES
            },
        )

    rows = list(
        map(
            record,
            [
                "wiki-0",
                "wiki-1",
                "wiki-0",
                "wiki-2",
                "wiki-1",
                "reddit-1",
                "reddit-0",
                "reddit-4",
            ],
        )
    )
    outcomes = g.strata(rows)
    assert outcomes["sample"]["wiki"] == dict(groups=3, paragraphs=5)
    data = g.pack(rows)[..., :5]
    assert v.recount(rows, data, outcomes) < 1.0e-12
    assert not v.eligible(outcomes) and not all(g.gates(outcomes).values())
    bad = copy.deepcopy(outcomes)
    bad["results"]["all"]["all"]["delta"]["region"]["f1"]["lo"] += 0.02
    with pytest.raises(AssertionError):
        v.recount(rows, data, bad)
