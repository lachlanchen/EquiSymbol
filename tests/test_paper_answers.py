"""Check source-only delivery and exact evidence conditions."""

from research.paper_answers import input as source, grade, check


def question(n):
    return dict(
        key=str(n),
        at=n,
        source=dict(question="x"),
        fields=[dict(location=k) for k in range(6)],
    )


def test_rotation():
    x = [dict(id=i, queries=[question(j) for j in range(i + 1)]) for i in range(3)]
    rows = list(source.build("new", x, 4))
    q = rows[2]["calls"][-1]
    assert q["serial"] == 9 and q["order"] == ["one", "images", "other", "several"]
    assert q["arms"]["other"]["paper"] == 0 and q["arms"]["other"]["index"] == 0
    assert (
        len(q["arms"]["one"]["fields"]) == 1 and len(q["arms"]["images"]["fields"]) == 5
    )
    assert q["arms"]["images"]["symbols"] is False
    x[1]["queries"][1]["source"] = None
    assert all(
        not a["fields"]
        for a in list(source.build("new", x, 0))[1]["calls"][1]["arms"].values()
    )


def test_joint():
    refs = [dict(sites=[4]), dict(sites=[0, 2])]
    x = dict(stop="stop", paper="source", fields=[2], text="A red fox")
    assert check.recount(x, ["red fox", "fox"], refs, "source").tolist() == [
        1,
        1,
        0,
        2 / 3,
    ]
    assert check.recount(x, ["red fox", "fox"], refs, "donor").tolist() == [1, 1, 0, 0]
    assert (
        check.recount(dict(x, stop="cap"), ["red fox", "fox"], refs, "source").sum()
        == 0
    )


def test_group():
    y = [
        dict(
            id=j,
            anchor={
                k: {s: int(k == "several") for s in grade.STATS} for k in grade.METHODS
            },
        )
        for j in range(44)
        for _ in range(1 + (j > 12))
    ]
    result = grade.effect(y, "anchor", 5)
    a = {"anchor": dict(contrasts=result)}
    assert grade.decision(a)["qualified"]
    result["one"]["f1"]["ci"][0] = 0.0
    assert not grade.decision(a)["qualified"]
