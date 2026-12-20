from io import BytesIO
from zipfile import ZipFile

import pytest

from research.visual_typesetting import grade as g, views as v
from tests.test_visual_typesetting import tray
from equisymbol.visual_dialogue import letterpress as lp


def test_stops():
    assert not g.immediate(None)
    for seq in ([[0, False]], [["close", 0, 1]]):
        key = "actions" if len(seq[0]) == 2 else "boundaries"
        r = dict(stop="stop", valid=True, parts=[], **{key: seq})
        assert g.immediate({"answer": {"record": r}})
        r[key] *= 2
        assert not g.immediate({"answer": {"record": r}})


def test_replay(monkeypatch):
    t = tray()
    monkeypatch.setattr(lp.Tray, "print", lambda _: t)
    monkeypatch.setattr(
        lp, "alphabet", lambda: {lp.ink.letter(c).digest: (c,) for c in "print 文字"}
    )
    f = BytesIO()
    p = lp.Pen(t)
    p.write([0, 1, 0], 0.2)
    p.write([0, 0, 1], -0.7)
    p.write([1, 0, 0], 0.1)
    reply = p.finish()
    with ZipFile(f, "w") as z:
        claim = v.archive(z, set(), reply, None)
    claim = v.c.orjson.loads(v.c.orjson.dumps(claim))
    with ZipFile(f) as z:
        alt = v.replay(z, set(), "omission", claim, None)
        assert alt.packet.payload == reply.packet.payload
        claim["record"]["scores"][0][1] = -0.2
        with pytest.raises(ValueError):
            v.replay(z, set(), "omission", claim, None)


def test_refusal_gate():
    data = []
    for k in range(4):
        turns = []
        for j in range(6):
            methods = {}
            for arm in v.ARMS:
                good = arm == "omission" or k == 0 or j >= 4
                methods[arm] = {}
                for view in v.VIEWS:
                    value = dict.fromkeys(g.original.METRICS, good)
                    methods[arm][view] = dict(
                        **value,
                        immediate=arm == "omission" and view == "absent",
                        failure="success" if good else "wrong_channels",
                    )
            turns.append(
                dict(methods=methods, variant=j // 2 if j < 4 else j - 2, zh=j % 2)
            )
        data.append(dict(turns=turns))
    scores = g.scores(data)
    assert all(g.conditions(scores).values())
    scores["supplied"]["omission"]["false_stop"] = 1
    assert not g.conditions(scores)["false_stops"]
