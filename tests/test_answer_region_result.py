from io import BytesIO
from zipfile import ZipFile
import pytest
import numpy as np
from PIL import Image
from research.answer_region import result as t, recount as verify
from research.visual_dialogue import common as c


def test_two_iou_implementations():
    rng = np.random.default_rng(8725)
    for hw, size in [
        ((2, 4), (8, 7)),
        ((3, 4), (5, 47)),
        ((8, 7), (17, 12)),
        ((1, 2), (5, 4)),
    ]:
        truth = rng.random(size[::-1]) < 0.5
        counts = verify.tables(truth, hw)
        for arr in [rng.random(hw) < 0.33, np.ones(hw, bool), np.zeros(hw, bool)]:
            mask = t.emit.r.expand(arr, size)
            grade = t.measurement(mask, truth, 0.6)
            expected = verify.recover(*counts, np.packbits(arr).tobytes().hex())
            assert expected == (
                grade["intersect"],
                grade["union"],
                grade["iou"],
                grade["area"],
            )


def test_two_cluster_estimators():
    ids = ["a", "a", "b", "c", "d", "e", "e"]
    a = np.arange(len(ids))
    stat = t.boot(ids, {"a": a, "b": a**2}, draws=1125)
    idx = [0, 0, 1, 2, 3, 4, 4]
    totals = np.stack([np.bincount(idx, x) for x in (a, a**2)], axis=1)
    assert (
        verify.compare(totals, np.bincount(idx), list(stat.values()), draws=1125)
        < 1e-12
    )
    assert stat["a"]["delta"] == 3.0


def test_incomplete_seal_cannot_open_references(monkeypatch):
    monkeypatch.setattr(t.s, "read", lambda *_: dict(verified=dict(answers=1)))
    monkeypatch.setattr(t.source, "sources", lambda *_: pytest.fail("Tried to join"))
    with pytest.raises(ValueError):
        t.acquire("wrong")


def test_complete_local_grade(tmp_path, monkeypatch):
    monkeypatch.setattr(t.s, "W", tmp_path)
    monkeypatch.setattr(t.s, "VALID", 4)
    monkeypatch.setattr(t.s, "SUBSET", 2)
    monkeypatch.setattr(t.fetch, "STORE", tmp_path)
    monkeypatch.setattr(t.s, "start", lambda *a: None)
    monkeypatch.setattr(t.s, "bind", lambda *a: {})
    rows = []
    reply = []
    truth = {}
    masks = {}
    for i in range(4):
        key = f"test-{i}.jpg"
        rgb = "abcc"[i]
        rows.append(
            dict(
                member="val/" + key,
                ordinal=i,
                question="Which?",
                size=[7, 5],
                grid=[2, 3],
                rgb=rgb,
                inspect=(i < 2),
            )
        )
        truth[key] = dict(
            question="Which?", answers=["one"] * (i + 1) + ["two"] * (9 - i)
        )
        target = np.zeros((5, 7), np.uint8)
        target[i:, :] = 255
        buff = BytesIO()
        Image.fromarray(target).save(buff, "PNG")
        masks[key.replace(".jpg", ".png")] = buff.getvalue()
        views = {}
        for v in t.emit.sequence(rows[-1]):
            scores = {}
            for k in t.emit.ARMS:
                p = np.array([[1, 1, 1], [1, 0, 1]], dtype=bool)
                if k != "paired" or v == "exchanged":
                    p[:] = False
                d = t.emit.r.Predicted(p.astype(float), 0.0, 1e-12)
                scores[k] = t.emit.decision(d, (7, 5))
            views[v] = dict(
                record=dict(
                    text="one" if v != "erased" else "zero",
                    stop="cap" if i == 2 else "close",
                    visible="packet",
                    feedback=[1, 2],
                    size=2,
                ),
                regions=scores,
                overlap=round(scores["paired"]["fraction"] * 35),
            )
        reply.append(dict(ordinal=i, rgb=rgb, views=views))
    with ZipFile(t.fetch.archive("annotations"), "w") as f:
        f.writestr("val_grounding.json", c.orjson.dumps(truth))
    with ZipFile(t.fetch.archive("masks"), "w") as f:
        for k, v in masks.items():
            f.writestr("val/" + k, v)
    releases = {}
    monkeypatch.setattr(t, "acquire", lambda _: (dict(overhead_test=True), reply, rows))
    monkeypatch.setattr(
        t.s, "release", lambda stage, *a, **kw: releases.update({stage: kw})
    )
    monkeypatch.setattr(t.s, "read", lambda stage, *a: releases[stage])
    t.main("sealed")
    verify.main("done")
    assert releases["recount"]["passed"]
    assert releases["result"]["answers"]["intact"]["full"] == 1
    assert releases["result"]["paired"]["iou_exchanged"]["low"] > 0
