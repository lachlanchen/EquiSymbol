"""Small guards for physical quotation scores. No corpus or checkpoint."""

from types import SimpleNamespace
from research.notice_lessons import grade as g
from research.notice_lessons import selection as pick


def test_one_to_one():
    assert g.located(
        " abc",
        [(0, 0, 1, 1), (1, 0, 3, 2), (2, 0, 4, 2), (3, 0, 6, 2)],
        [None, [1, 1], [2, 1], [3, 1]],
    )
    assert not g.located("aa", [(0, 0, 2, 2), (0, 0, 2, 2)], [[1, 1], [3, 1]])
    assert not g.located("a", [(0, 0, 2, 2)], [[2, 1]])
    assert g.located(
        "abcd", [(i, 0, i + 1, 1) for i in range(4)], [[i, 0] for i in range(5)]
    )
    assert not g.located(
        "a b", [(0, 0, 1, 1), (1, 0, 2, 1), (2, 0, 3, 1)], [[0, 0], None, [1, 0]]
    )


def test_same_reference():
    q = dict(
        answer="ok", action="quote", start=2, stop=4, boxes=[[2, 0, 3, 1], [3, 0, 4, 1]]
    )

    def read(k):
        return SimpleNamespace(characters=list("hi"), unidentified=[])

    refs = [((0, 2), ["hi"]), ((2, 4), ["at"])]
    xy = [[i, 0] for i in range(4)]
    for media in ("pictured", "typed"):
        a = g.compare(q, read, refs, xy, media)
        assert a["exact"] == a["word_elsewhere"] == 1 and not a["located"]
        b = g.compare(q, read, [*refs, ((2, 4), ["hi"])], xy, media)
        assert b["located"] and not b["word_elsewhere"]
        assert not any(g.compare(None, read, refs, xy, media).values())


def test_unseen_rule():
    assert pick.norm("Can A 1?") == pick.norm("can_a1")
    assert pick.reserve_question("A?") == pick.reserve_question("_a")
    assert g.normalize("One, the Two!") == ["one", "two"]
    assert g.quality(["one", "one"], ["one", "two"]) == 0.5


def test_policy_unit():
    rows = []
    for article, n in (("first", 1), ("second", 3)):
        for i in range(n):
            arms = {a: dict.fromkeys(g.METRICS, 0) for a in g.s.ARMS}
            arms["small"]["f1"] = int(article == "first")
            rows.append(dict(group=article, ready=True, arms=arms))
    d = g.summarize(rows)
    assert d["table"]["small"]["questions"]["f1"] == 0.25
    assert d["table"]["small"]["policy"]["f1"] == 0.5
    assert d["small_minus"]["full"]["f1"] == [0.5, 0.0, 1.0]


def test_independent_view_recount():
    from research.notice_lessons import verify as v

    cases = []
    for panel in ("pictured", "typed"):
        for i in range(120):
            arms = {a: dict.fromkeys(g.METRICS, 0) for a in g.s.ARMS}
            arms["small"]["f1"] = ((i % 13) + 2) / 15
            arms["original"]["f1"] = ((i % 11) + 2) / 15
            arms["small"]["exact"] = int(i % 3 == 1)
            arms["small"]["located"] = int(i % 6 == 1)
            cases.append(
                dict(
                    group=str(i % 8),
                    ready=True,
                    arms=arms,
                    view=panel,
                    long=i % 3 == 0,
                    seen=bool(i % 5),
                )
            )
    score = {}
    for m in g.s.VIEWS:
        rows = [r for r in cases if r["view"] == m]
        score[m] = dict(
            all=g.summarize(rows),
            unseen=g.summarize([r for r in rows if not r["seen"]]),
            long=g.summarize([r for r in rows if r["long"]]),
        )
    drift, count = v.verify_slices(cases, score)
    assert drift < 1e-9 and count == 72
    q, h = g.gates(score)
    assert v.decision(score) == (all(q.values()), all(h.values()))


def test_independent_matching():
    from research.notice_lessons import verify as v
    import random

    gen = random.Random(301)
    for i in range(100):
        n = gen.randrange(1, 12)
        boxes = [(k, 0, k + gen.randrange(1, 5), 1) for k in range(n)]
        chars = ["x" if gen.randrange(6) else " " for _ in boxes]
        points = [
            [k, 0] if gen.randrange(5) else None for k in range(gen.randrange(1, 13))
        ]
        assert g.located(chars, boxes, points) == v.matched(chars, boxes, points)


def test_original_page_operand():
    from equisymbol.paragraph_reader import Operand
    from research.notice_lessons.emit import initial

    ink = SimpleNamespace(add=lambda x: x, picture=lambda x: x)
    x = Operand(2, 3, None, "paper", "proposal", [[1, 1, 2, 2]])
    answer = SimpleNamespace(
        operation="quote", packet=lambda: "proposal", operands=(x,)
    )
    r = SimpleNamespace(answer=answer, decision=SimpleNamespace(probability=0.2))
    assert initial(ink, r) == dict(
        action="quote",
        start=2,
        stop=3,
        answer="proposal",
        boxes=x.boxes,
        source="paper",
        probability=0.2,
    )
    answer.operation = "sum"
    assert initial(ink, r)["operands"][0]["source"] == "paper"


def test_initial_always_short(monkeypatch):
    from research.notice_lessons import emit

    flags = {}
    monkeypatch.setattr(emit.lessons, "locations", lambda *args: (1, 2))
    monkeypatch.setattr(emit, "initial", lambda *args: dict(action="declined"))

    def pick(view, scores, limited=False):
        flags.setdefault(scores, []).append(limited)
        return 96 if limited else 145

    monkeypatch.setattr(emit.fit, "choose", pick)
    monkeypatch.setattr(
        emit,
        "quote",
        lambda ink, n: dict(action="quote", start=0, stop=n, boxes=(0, n)),
    )
    lens = SimpleNamespace(fields=lambda v: ([], [{}]), inspect=lambda *args: None)
    original = SimpleNamespace(region=lambda i, j: (i, j))
    models = {k: (lambda *a, k=k: k) for k in ("initial", "small", "full")}
    a = emit.observe(SimpleNamespace(original=original), lens, models, None)
    assert flags == {"initial": [True], "small": [False, True], "full": [False]}
    assert [a[k]["stop"] for k in ("initial", "small", "limited", "full")] == [
        96,
        145,
        96,
        145,
    ]


def test_hidden_probability_drift_is_separate():
    import pytest
    from research.notice_lessons.freeze import same_output

    def one(p, **changes):
        arm = dict(start=8, stop=10, source="ink", answer="signs", probability=p)
        arm.update(changes)
        return dict(view="picture", arms=dict(small=arm))

    assert same_output(one(0.5), one(0.5 + 2**-24)) == {"small": 2**-24}
    for edit in (
        dict(start=7),
        dict(source="new"),
        dict(answer="other"),
        dict(stop=20),
        dict(probability=float("nan")),
    ):
        with pytest.raises(AssertionError):
            same_output(one(0.5), one(0.5, **edit))
