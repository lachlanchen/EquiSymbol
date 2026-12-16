"""The lookup test with known whole families, paired outcomes and missing books."""

import numpy as np
import torch
import pytest

from research.glyph_law.consult import score as s, emit, recount
from equisymbol import decide as d
from radial.stream_folio import Folio, Glyph
from PIL import Image


def response(fam, role, length, bag, context):
    return dict(family=fam, role=role, scores=dict(length=length, bag=bag, context=context))


def test_family_weights():
    rows = [
        response(0, 1, 0, 3, 3),
        response(1, 1, 1, 1, -1),
        response(0, 0, 0, 3, -5),
        response(0, 1, 1, 2, 1),
        response(1, 0, 1, -1, 0),
    ]
    stats = s.details(rows)
    assert stats["context"]["hits"] == [2, 2] and stats["context"]["correct"] == 4
    assert stats["context"]["balanced"] == pytest.approx(5 / 6)
    assert stats["length"]["hits"] == [1, 2]
    assert stats["bag"]["hits"] == [1, 3]
    assert stats["length"]["balanced_nats"] == pytest.approx(
        0.5 * ((np.log(2) + np.log(1 + np.exp(1))) / 2 + (np.log(2) + 2 * np.log(1 + np.exp(-1))) / 3)
    )
    grouped = s.group(rows)
    assert grouped.tolist() == [[1, 2, 1, 1, 0, 2, 1, 2], [1, 1, 0, 1, 1, 1, 1, 0]]
    opp = s.opposite(grouped)
    assert opp["pairs"] == 3 and opp["families"] == 2
    assert opp["bag"] == dict(both=1, every=1)
    assert opp["context"] == dict(both=2, every=1)
    actual = s.intervals(grouped, 64)
    np.testing.assert_allclose(recount.repeat(recount.aggregate(rows), 64), list(actual.values()))
    rng = np.random.default_rng(8126551)
    alt = []
    for _ in range(64):
        x = s.details([r for family in rng.integers(2, size=2) for r in rows if family == r["family"]])
        alt.append(x["context"]["balanced"] - x["bag"]["balanced"])
    np.testing.assert_allclose(actual["context_minus_bag"], np.percentile(alt, [2.5, 97.5]))


def test_overlength_and_missing_titles():
    def row(score, right=False, whole=False):
        return dict(
            task="search",
            scores=None if score is None else dict.fromkeys(s.NAMES, score),
            found=right,
            right=right,
            duplicate=False,
            whole=whole,
            strict=False,
        )

    r = s.rates([row(0, 1, 1), row(None), row(-2, 1), row(2), row(4, 1, 1)])
    assert r["context"] == dict(
        requests=2, rate=0.4, rate_in_range=0.5, found=1, correct=1, whole=1, strict=0
    )
    assert r["all"]["requests"] == 4 and r["all"]["whole"] == 2
    assert not r["never"]["whole"] and r["in_range"] == 4


def test_deployment_inclusive_limits():
    groups = {t: dict(n=n, context=dict(requests=n // 50)) for t, n in emit.TOTAL.items()}
    for lang in ("en", "zh"):
        groups["search_" + lang] = dict(n=512, context=dict(requests=461))
    groups["search"]["context"]["whole"] = 850
    assert s.deployment(groups)["passed"]
    groups["mgsm"]["context"]["requests"] = 11
    assert not s.deployment(groups)["passed"]
    groups["mgsm"]["context"]["requests"] = 10
    groups["search_zh"]["context"]["requests"] = 460
    assert not s.deployment(groups)["passed"]


def test_independent_reference(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    q = Folio(
        tuple(
            Glyph.from_image(Image.new("L", (16, 16), color=i * 13), text=chr(i + 65), method="typed")
            for i in range(12)
        )
    )
    weights = {k: rng.standard_normal(n + 1) for k, n in zip(d.FEATURES, d.DIMENSIONS)}
    weights["context"][-1] = -1e6
    gate = d.Gate(d.load_reader(), weights["context"])
    assert gate.decide(q).request is None
    run = emit.Run(gate, weights)
    v, p = run.predict("search", q)
    assert v["context"] == gate.decide(q).score and p["question"] == q.fingerprint
    assert p["right"] > p["left"] >= 0
    assert run.predict("numbers", q)[1] is None
    assert run.predict("search", Folio(q.cells * 23)) == (None, None)
    assert run.reverse == 2 and run.worst < 1e-8
    monkeypatch.setattr(recount.fit, "CONTROL", tmp_path / "controls.bin")
    monkeypatch.setattr(recount.fit, "WEIGHTS", tmp_path / "active.bin")
    np.concatenate([weights["length"], weights["bag"]]).astype("<f8").tofile(recount.fit.CONTROL)
    weights["context"].astype("<f8").tofile(recount.fit.WEIGHTS)
    probe = recount.Forward()
    try:
        row = dict(task="search", scores=v, pointer=p, surface=q.fingerprint, width=len(q))
        assert max(probe.check(q, row)) < 1e-8
        row["scores"]["context"] *= -1
        with pytest.raises(AssertionError):
            probe.check(q, row)
    finally:
        probe.close()
