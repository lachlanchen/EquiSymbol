from __future__ import annotations
import numpy as np
import pytest
import torch
from radial.stream_sign_index import BlockHead, unit
from research.compile_stream_oracle import compile_blocks
from research import emit_stream_oracle as optical, grade_stream_oracle as grade
from research.stream_oracle_fit import TAGS
from research.stream_oracle_release import bookname, reserve, checked


def examples():
    sizes = np.array([1, 2, 5, 1, 1, 2], np.int32)
    return dict(
        train=np.arange(12, dtype=np.int32),
        classes=np.arange(10, 16, dtype=np.int32),
        sizes=sizes,
        source=np.array([bytes([c]) * 32 for c in range(12)], "V32"),
    )


def test_overlap_including_ties_blank_and_early():
    y = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0]], dtype=torch.float32)
    query = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 1, 0]], dtype=torch.float32)
    order, v, o = optical.dice(query, y, np.array([1, 2, 1, 1]))
    np.testing.assert_array_equal(order[:, 0], [0, 1, 2, 0])
    np.testing.assert_array_equal(o, [0, 1, 3, 0])
    np.testing.assert_allclose(v[:, 0], [0, 1, 2 / 3, 2 / 3])


def test_masks_and_acceptance_ties():
    rows = [
        dict(category=42, eligible=True, literal="x", enrolled=True, training=0, source="A"),
        dict(category=54, eligible=True, literal=None, enrolled=True, training=0, source="B"),
        dict(category=14, eligible=False, literal="y", enrolled=True, training=5, source="H"),
    ]
    _, scopes, _ = grade.masks(rows)
    assert [
        scopes[k].sum() for k in ("enrolled", "strict", "known", "outside", "all_names", "unambiguous")
    ] == [2, 2, 0, 1, 2, 1]
    p = np.r_[1.0, 0.8, 0.8]
    assert grade.cut(np.array([True, True, False]), p) == 1.0
    assert grade.cut(np.array([True, False, True]), np.ones(3)) is None
    assert grade.cut(np.r_[np.ones(19), 0], np.ones(20)) == 1.0


def test_clustered_difference():
    a = np.array([1, 1, 1, 0, 0, 0])
    b = np.array([0, 0, 0, 0, 0, 1])
    out = grade.compare(a, b, np.array([7, 7, 7, 7, 7, 8]))
    assert out["categories"] == 2 and out["delta"] == pytest.approx(1 / 3)
    assert out["equal_identity"] == pytest.approx(-0.2)
    assert out["interval"] == pytest.approx([-1, 0.6])
    with pytest.raises(ValueError):
        checked("")


def test_closed_synthetic_reply_matrix(monkeypatch, tmp_path):
    a = examples()
    assert reserve(a)["first"][0].tolist() == [0, 1, 3, 8, 9, 10]
    rng = np.random.default_rng(471)
    x = unit(rng.normal(size=(271, 128)))
    compact = BlockHead(compile_blocks(x, steps=1))
    support = optical.assemble(x[:12], a)
    z = optical.response(x[:12], np.ones(12), support, a, x, compact)
    for name, (ids, sizes) in reserve(a).items():
        np.testing.assert_array_equal(z[name + "_sha256"], a["source"][ids[z[name + "_support"]]])
    assert (z["literal_rank"][:, 0] == np.arange(12)).all()
    assert (z["five_support"] == np.arange(12)).all()
    slots = np.array([str(k) for k in range(len(x))])
    rows = [
        dict(category=int(c), eligible=True, training=3, literal=slots[k], enrolled=True, source="G")
        for k, c in enumerate(np.repeat(a["classes"], a["sizes"]))
    ]
    monkeypatch.setattr(grade.data, "records", lambda *args: iter(rows))
    monkeypatch.setattr(grade, "LOCAL", tmp_path)
    monkeypatch.setattr(grade, "DRAW", 48)
    cuts = {}
    for p in ("val", "test"):
        for t in (*TAGS, "dice"):
            np.savez(tmp_path / bookname(p, t), **z)
        report = grade.grade(p, a, slots, cuts)
        assert grade.choose(report) == "native-1"
        assert report["arms"]["native-1"]["five"]["enrolled"]["correct"] == 12
        assert report["paired"]["supervision-1.five.enrolled"]["interval"] == [0.0, 0.0]


def test_recount_ranking_and_blank_coverage():
    from research.verify_stream_oracle import block_vectors, check_top, shots, confirm, threshold

    rng = np.random.default_rng(24)
    v = unit(rng.normal(size=(300, 128)))
    raw = compile_blocks(v, steps=2)
    shorter = BlockHead(raw)
    np.testing.assert_allclose(shorter.dense(), block_vectors(raw, len(v)), rtol=0, atol=1e-14)
    a = examples()
    output = optical.response(v[:6], np.ones(6), optical.assemble(v[:12], a), a, v, shorter)
    idx = reserve(a)["first"][0]
    sim = shots(v[:6] @ v[:12].T, idx, a["sizes"], "native-1")
    assert check_top(sim, output, "five", slice(None), "native-1") < 1e-12
    output["five_confidence"][0] = 0.3
    with pytest.raises(AssertionError):
        check_top(sim, output, "five", slice(None), "native-1")
    ids = np.repeat([1, 2, 3], [50, 1, 5])
    yes = rng.integers(2, size=len(ids))
    no = rng.integers(2, size=len(ids))
    confirm(1, 0, ids, yes - no, grade.compare(yes, no, ids))
    p = np.r_[0.9, 0.8, 0.8, np.full(53, 0.1)]
    assert threshold(p, yes) == grade.cut(yes, p)
