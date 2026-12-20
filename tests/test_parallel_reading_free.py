from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from research.parallel_reading import free as x, closure as q
from equisymbol.visual_dialogue.surface import Surface, SIZE


def sample():
    data = []
    for i in range(36):
        data.append(
            dict(
                id=f"math/{i//2}/{i%2}",
                i=i,
                task="number",
                part="math",
                parent=f"math/{i//2}",
                form=x.p.s.OPTIONS[i % 2],
                limit=x.p.s.LIMIT["number"][i % 2],
                png="pictured",
                wording="typed",
                views=dict(typed=dict(n=40 - i), picture=dict(n=69 - i) if i else None),
            )
        )
    return data


def test_batching():
    cases = sample()
    batches = list(x.batches(cases))
    assert len(batches) == 8
    assert sum(len(g) for _, g in batches) == 71
    for v, g in batches:
        assert len(g) <= 16
        assert len({t["limit"] for t in g}) == len({t["form"] for t in g}) == 1
        assert g == sorted(g, key=lambda t: t["views"][v]["n"])
    with pytest.raises(ValueError):
        x.paths("pages", "predict")


def test_render_and_reopen(tmp_path, monkeypatch):
    cases = sample()[:4]
    with ZipFile(tmp_path / "in.zip", "w"):
        pass
    monkeypatch.setattr(x.device.pp, "processor", lambda: None)
    monkeypatch.setattr(x.device, "tick", lambda: 100.0)
    monkeypatch.setattr(
        x.past, "get", lambda p, z, t, v: SimpleNamespace(ids=[2] * t["views"][v]["n"])
    )
    writer = Surface()
    scores = np.zeros(SIZE, dtype=np.float32)
    for token in (*writer.index.joint.alphabet.encode("Same 已"), 151645):
        scores.fill(0)
        scores[token] = 1
        writer.step(scores)
    reply = writer.finish()
    monkeypatch.setattr(
        x.network, "generate", lambda m, qs, d, limit: [reply] * len(qs)
    )
    arm = "regular"
    emeta = x.produce(None, None, cases, tmp_path / "in.zip", tmp_path)
    gpu = dict(base="frozen")
    emeta.update(task=x.TEST, arm=arm, bindings={}, gpu=gpu, weights="weight")
    dest = tmp_path / "result.json"
    key = x.c.save(dest, emeta)
    monkeypatch.setattr(x, "paths", lambda task, model: (dest, tmp_path))
    data = {arm: dict(weights="weight", gpu=gpu)}
    result = q.authenticate(x.TEST, arm, key, {}, data, cases, None)
    assert result["calls"] == 7 and result["stops"] == {"close": 7}
    cases[0]["wording"] = "changed"
    with pytest.raises(ValueError):
        q.authenticate(x.TEST, arm, key, {}, data, cases, None)
    (tmp_path / x.past.FILES[2]).write_bytes(b"damaged")
    with pytest.raises(ValueError):
        q.read(x.TEST, arm, key)
