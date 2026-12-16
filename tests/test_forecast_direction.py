"""Finite fixtures for the eight-picture, unchanged-page latent test."""

import math
import numpy as np
import pytest
import torch

from research.glyph_law.future import direction as d


def test_recession_can_look_like_forecasting():
    x = np.array([[2.0, 0.0]])
    y = np.array([[0.0, 2.0]])
    z = np.array([[0.0, -2.0]])
    conditions = {"detached": -x, "displaced": z, "ahead": y}
    out, proof = d.metrics(x, y, z, conditions)
    assert out["recession"][0] == pytest.approx(1 / math.sqrt(2))
    assert out["detached_aligned"][0] == pytest.approx(1 / math.sqrt(2))
    assert out["detached"][0] == 0
    assert out["ahead"][0] == 1 and out["displaced"][0] == -1
    assert proof["peak"] == 0


def test_orientation_and_zeros():
    rng = np.random.default_rng(12)
    a, b, c, p = rng.normal(size=(4, 16, 31))
    a[0] = 0
    b[1] = a[1]
    c[2] = b[2]
    p[3] = 0
    forecast = dict(detached=a, displaced=p, ahead=-p)
    x, proof = d.metrics(a, b, c, forecast)
    y, _ = d.metrics(a, c, b, forecast)
    assert np.allclose(x["detached"], 0, rtol=0, atol=1e-15)
    assert np.array_equal(x["ahead"], -y["ahead"])
    assert x["ahead"][2] == x["ahead"][3] == 0
    assert np.allclose(x["ahead"], x["ahead_raw"] - x["ahead_removed"])
    assert proof["zeros"]["initial"] == proof["zeros"]["choice"] == proof["zeros"]["difference"] == 1


def test_exact_public_stamp_history():
    ink = torch.arange(2048).byte().reshape(8, 256)
    key = d.check_public(None, ink)
    assert len(key) == 64
    h = d.canvas(ink[None])
    assert h.event.size() == (1, 9)
    assert h.event[0, 0] == d.language.BEGIN
    assert torch.equal(h.ink[0, 1:, 1], ink.float() / 255)


def test_physical_pair_order():
    def render(s):
        return None if "#" in s else torch.tensor([ord(a) for a in s.upper()])

    assert d.pair("ABC", "########", render)[1] == "short"
    assert d.pair("A" * 9, "########", render)[1] == "absent"
    assert d.pair("A" * 9, "a" * 8 + "B", render)[1] == "same"
    assert d.pair("A" * 9, "AB" + "a" * 7, render)[1] == "ok"
    labels = []
    for g in ("opus", "flores"):
        for i in range(512):
            for target in ("en", "zh"):
                labels.append(
                    dict(
                        id=g + str(i) + target,
                        key=i,
                        corpus=g,
                        direction=target,
                        answer=(str(i) * 9 if target == "en" or i > 3 else "#"),
                    )
                )
    status, cases = d.choose(labels, labels, render)
    assert len(status) == 1024 and len(cases) == 2040
    for i in range(0, len(cases), 2):
        assert cases[i][:2] == cases[i + 1][:2]
        assert cases[i][2] == 0 and cases[i + 1][2] == 1
        assert torch.equal(cases[i][5], cases[i + 1][4])


def test_anchor_decoder_never_consumes_ending():
    class Echo:
        def encode(self, *args):
            return None

        def decode(self, enc, h):
            out = torch.zeros(h.event.shape + (384,))
            out[:, :, :256] = h.ink[:, :, 0]
            return out, None

    net = Echo()
    eyes = type("Eyes", (), dict(model=net, camera=None))()
    drawn = torch.arange(8 * 256).byte().reshape(8, 256)
    probe = torch.zeros_like(drawn)
    jobs = [
        (0, 0, j, None, real, other) for j, (real, other) in enumerate([(drawn, probe), (probe, drawn)])
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(d.original.external, "page", lambda q: type("Q", (), dict(page=q))())
        mp.setattr(d.page, "observe", lambda *args: ())
        outputs, checks = d.collect(eyes, {name: (net, lambda x: x) for name in d.ARMS}, jobs)
    assert not outputs["x"].any() and not outputs["ahead"].any()
    assert np.array_equal(outputs["y"], outputs["z"][::-1])
    assert outputs["y"].any() and checks["same_initial"] == 2


def test_reciprocal_bootstrap():
    plan = []
    rows = []
    for g in range(4):
        for i in range(256):
            included = g == 0 or i >= 8
            plan.append(dict(group=g, reason="ok" if included else "same"))
            if included:
                rows.extend([0, g / 4])
    keys = ["ahead", "ahead-detached", "ahead-displaced"]
    r = d.summary(plan, {key: np.asarray(rows) for key in keys}, trials=100)
    assert r["passed"] and r["macro"]["ahead"]["value"] == 0.1875
    assert r["macro"]["ahead"]["bounds"] == [0.1875, 0.1875]


def test_independent_arithmetic():
    from research.glyph_law.future import decompose as alternate

    rng = np.random.default_rng(500)
    sample = rng.normal(size=(6, 11)).astype(np.float32)
    x, y, z, *outputs = sample.astype(np.float64)
    one = alternate.decompose(*sample[:3], **dict(zip(d.ARMS, sample[3:], strict=True)))
    data, _ = d.metrics(x, y, z, dict(zip(d.ARMS, outputs, strict=True)))
    assert all(abs(one[k] - v) < 1e-15 for k, v in data.items())
    cells = []
    for g in range(4):
        for i in range(256):
            cells.append(dict(unit=i, group=g, reason="ok" if (i + g) % 11 != 0 else "absent"))
    size = sum(2 for item in cells if item["reason"] == "ok")
    numbers = {k: rng.normal(size=size) for k in one}
    receipt = d.summary(cells, dict(numbers), trials=809)
    signed = alternate.replay(cells, numbers, receipt, trials=809)
    assert signed["max_abs"] < 1e-12 and signed["intervals"] == 5 * len(one)
