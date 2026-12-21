"""The absence mark must not hide a present-field loss. No held data."""

from itertools import repeat
import pytest

from research.amount_reader import amounts, grade as g, recount as r


def book():
    prices = []
    for index, (role, value) in enumerate(
        zip(g.s.ROLES, ["1,900", "42.0", "2000", "2000", None], strict=True)
    ):
        if value is None:
            continue
        y = 20 * index
        prices.append(
            dict(
                category=role,
                words=[
                    dict(
                        text=value,
                        is_key=False,
                        quad=dict(
                            x1=0, x2=20, x3=20, x4=0, y1=y, y2=y, y3=y + 10, y4=y + 10
                        ),
                    )
                ],
            )
        )
    return dict(meta=dict(image_size=dict(width=50, height=100)), valid_line=prices)


def phase(values, boxes, timing, compact=True):
    def answer(v):
        return dict(record=dict(text=v, stop="stop", valid=v is not None))

    if not compact:
        return dict(passages=list(map(answer, values)), seconds=timing, decode_s=0.001)
    fs = [
        dict(
            site=j + 1 if v != "?" else 0,
            value=v,
            status="absent" if v == "?" else "complete" if v else "incomplete",
            witness=(v != "?"),
        )
        for j, v in enumerate(values)
    ]
    return dict(
        fields=fs,
        scores=[[1, 2, 2, 2, 2] for _ in fs],
        seconds=timing,
        decode_s=0.001,
        boxes=boxes,
    )


def test_present_and_formatting():
    b = book()
    fields = amounts.label(b)
    boxes = [x["box"] for x in fields["candidates"]]
    prices = ["1900", "42.0", None, "2000", "?"]
    for method in ("joint", "form", "questions"):
        values = ["\n".join(v or "-" for v in prices)] if method == "form" else prices
        call = phase(values, boxes, 0.01, method == "joint")
        result = g.scores(fields, method, call)
        r.verify(
            r.truth(b), r.issue(method, call), call.get("boxes", []), result["fields"]
        )
        assert sum(x["digits"] for x in result["fields"]) == 4
        assert sum(x["exact"] for x in result["fields"]) == 3
        assert not result["all_five"]
        assert sum(x["format_error"] for x in result["fields"]) == 1
    wrong = phase(["12\n?\n?\n?"], [], 0.1, False)
    assert all(x["incomplete"] for x in g.scores(fields, "form", wrong)["fields"])


def test_twins_and_change():
    values = amounts.label(book())
    boxes = [x["box"] for x in values["candidates"]]
    prices = [x["target"] for x in values["values"]]
    boxes[2], boxes[3] = boxes[3], boxes[2]
    score = g.scores(values, "joint", phase(prices, boxes, 0.1))
    assert score["all_five"]
    assert sum(z["location"] for z in score["fields"]) == 2
    assert sum(z["available"] for z in score["fields"]) == 4
    assert sum(z["grounded"] for z in score["fields"]) == 2
    assert not g.matches("1999,-") and not r.visible("1999,-")
    assert g.digits("-1.00") != g.digits("+1,00")


def test_bootstrap_both_gates():
    ann = amounts.label(book())
    boxes = [x["box"] for x in ann["candidates"]]
    full = [x["target"] for x in ann["values"]]
    rows = []
    for i in range(18):
        arms = {}
        for name in g.METHODS:
            values = (
                ["?", *full[1:]] if name in ["independent", "constrained"] else full
            )
            values = ["\n".join(values)] if name == "form" else values
            small = name not in ("form", "questions")
            clock = 0.01 if small else 1.05 + 0.1 * i
            result = phase(values, boxes, clock, small)
            arms[name] = g.scores(ann, name, result)
        rows.append(
            dict(
                rgb=str(i // 2),
                arms=arms,
                statuses=[x["status"] for x in ann["values"]],
                duplicate=True,
            )
        )
    result = g.report(rows)
    assert r.intervals(rows, result) == 28
    assert result["distinct"] == 9
    assert result["joint_minus"]["independent"]["exact"]["value"] == pytest.approx(0.2)
    joint = dict(zip(g.s.FOLDS, repeat(result), strict=False))
    assert all(g.decisions(joint).values())
    result["joint_minus"]["form"]["present_exact"]["lo"] = -0.02
    criteria = g.decisions(joint)
    assert (
        criteria["timing_above_100"]
        and not criteria["parity"]
        and not criteria["matched_hundredfold"]
    )
