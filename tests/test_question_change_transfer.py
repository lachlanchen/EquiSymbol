"""Physical correspondence, competing alternatives, and question-source interaction."""

from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from research.question_change import align as a, targets as t


class Simple:
    def encode(self, word, out_type):
        return [10] * len(word)

    def encode_as_immutable_proto(self, text):
        return NS(
            pieces=[NS(surface=c, id=5 + i, begin=i, end=i + 1, piece=c) for i, c in enumerate(text)]
        )


def test_align():
    e = Simple()
    item, first, m = a.encode(e, "何？", "a 𠂇\n")
    assert item["id"].tolist() == [0, 11, 11, 2, 2, 6, 7, 8, 9, 2]
    assert item["left"].tolist() == [-1] * 5 + [0, -1, 2, -1, -1]
    assert first == 5 and m["empty_or_space"] == 2
    assert a.trimmed("a  b ", 1, 5) == (3, 4)
    assert a.identifier(0) == 3
    with pytest.raises(ValueError):
        a.identifier(2)
    assert a.encode(e, "a", "x" * 507)[0] is not None
    assert a.encode(e, "a", "x" * 508)[2]["long"] == 1
    assert a.encode(e, "b", "  ")[2]["no_interval"] == 1


def test_paired():
    table = np.array([(0, 7, 4, 1), (7, 8, 5, 1), (0, 7, 4, 1), (0, 0, 0, 0)], a.TABLE)
    data = np.zeros(15, a.PIECE)
    flag, count = a.join(table, data, ["same", "same", "other", "same"], [(0, 1), (0, 2), (0, 3)])
    assert flag.tolist() == [True, False, False] and count["different_text"] == 1
    data["id"][4] = 91
    assert a.join(table, data, ["x"] * 4, [(0, 1)])[1]["different_alignment"] == 1


def test_routes():
    rng = np.random.default_rng(1765)
    for length in (5, 18, 53):
        x, y = rng.normal(size=(2, length)).astype("f4")
        a = np.arange(length) * 7 + 42
        b = a + 1
        a[:2] = b[:2] = -1
        law = t.competing(*(torch.tensor(m[None]) for m in (x, y, a, b)))
        eligible = [
            ((x[i] + y[j]) * 0.5, a[i] * 96 + b[j] - a[i] - 1)
            for i in range(2, length)
            for j in range(i, length)
            if b[j] - a[i] <= 96
        ]
        eligible.sort(reverse=True)
        p = np.exp([v for v, k in eligible])
        p /= p.sum()
        assert float(law.retained[0]) == pytest.approx(p[:64].sum())
        codes = law.codes[0].tolist()
        assert codes[: len(eligible)] == [k for v, k in eligible[:64]]
        assert all(c == -1 for c in codes[len(eligible) :])
        np.testing.assert_allclose(law.mass[0, : len(eligible)], p[:64] / p[:64].sum(), rtol=3e-6)


def test_routes_repeat():
    a = torch.tensor([[0, 0, 1]])
    u = t.competing(a * 0, a * 0, a, a + 1)
    mark = torch.zeros(97)
    mark.scatter_add_(0, u.codes[0].long().clamp_min(0), u.mass[0])
    assert mark[0] == pytest.approx(0.5) and mark[1] == pytest.approx(1 / 3)
    assert mark[96] == pytest.approx(1 / 6)
    with pytest.raises(RuntimeError):
        t.competing(a * 0, a * 0, a - 3, a - 2)


def test_anchor_addresses():
    left = np.arange(90)
    left[:20] = -1
    importance = np.zeros(90)
    importance[::3] = 1
    active = t.positions(importance, left)
    assert len(np.unique(active)) == 32
    assert set(range(21, 69, 3)) <= set(active)
    assert active.min() >= 20
    assert active.max() == 89


def test_difference():
    hidden = torch.zeros((2, 54, 1024))
    tokens = np.zeros((2, 54), a.PIECE)
    tokens["left"] = -1
    for i, start in enumerate([8, 12]):
        tokens["left"][i, start : start + 3] = [8, 15, 20]
        hidden[i, start : start + 3, 16] = torch.tensor([0, 3, 4]) + 7 * i
    z = torch.zeros((2, 54))
    keys, w = t.displacements(tokens, z, z, hidden, [8, 12], 1, t.frame())
    assert keys[0, :3].tolist() == [8, 15, 20] and np.max(np.abs(w)) == 0
    hidden[1, 12, 4] = 3
    _, w = t.displacements(tokens, z, z, hidden, [8, 12], 1, t.frame())
    assert np.linalg.norm(w[0, 0]) > 0
    np.testing.assert_array_equal(w.sum(1), np.zeros((1, 128)))
    np.testing.assert_array_equal(w[0, 3:], np.zeros((29, 128)))
