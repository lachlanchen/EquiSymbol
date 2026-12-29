"""Numerical audit of the live map from views to a single reply."""

import math
import numpy as np
import torch
import pytest

from equisymbol import turn_reader as reader, turn_attention as law


def test_every_band_weight_contributes_to_the_denominator():
    rng = np.random.default_rng(412)
    plan = (reader.ws.m.Window(0, 7, 0, 3), reader.ws.m.Window(1, 7, 3, 7))
    n = 7
    for _ in range(48):
        header = rng.normal(size=(2, reader.EXTRAS))
        start = rng.normal(size=(2, n, 96))
        previous = rng.random(n)
        previous /= previous.sum()
        rows = []
        mass = np.zeros((n, 96))
        location = np.empty(n)
        for j, part in enumerate(plan):
            src = start[j]
            eye = np.arange(n)
            good = ((eye >= part.first) & (eye < part.stop))[:, None]
            weight = np.where(good & (eye[:, None] + np.arange(96) < n), np.exp(src), 0)
            weight /= weight.sum()
            s = slice(part.first, part.stop)
            q = weight[s]
            location[s] = rng.normal(size=len(q))
            values = np.stack(
                [location[s], np.log(q.sum(1)), np.log(q.max(1)), q.argmax(1)], 1
            )
            rows.append((header[j], values))
            kernel = np.exp(header[j, -law.SLOTS :])
            for i in range(part.first, part.stop):
                logits = kernel[np.searchsorted(law.BREAKS, eye - i, side="right")]
                ratio = np.dot(previous, logits) / logits.mean()
                mass[i] = len(q) / n * math.exp(header[j, 0]) * weight[i] * ratio
        got = reader.decision(plan, rows, previous)
        answer = np.dot(np.array([3.0, 4.0]) / n, np.exp(header[:, 1 : 1 + law.WORDS]))
        all_mass = np.r_[mass.flatten(), answer]
        winner = all_mass.argmax()
        if winner < n * 96:
            i, k = divmod(winner, 96)
            assert (got.left, got.right, got.word) == (i, i + k + 1, None)
        else:
            assert got.word == winner - n * 96
        assert got.probability == pytest.approx(
            all_mass.max() / all_mass.sum(), rel=2e-12
        )
        assert got.bank_mass == pytest.approx(answer.sum() / all_mass.sum(), rel=2e-12)
        assert np.allclose(got.location, np.exp(location) / np.exp(location).sum())
        neutral = reader.decision(plan, rows)
        flat = reader.decision(plan, rows, np.ones(n) / n)
        assert neutral.probability == pytest.approx(flat.probability, abs=1e-12)


def test_first_address_and_zero_history():
    plan = reader.ws.m.windows(1, 1)
    k = np.zeros(reader.EXTRAS)
    row = (k, np.zeros((1, 4)))
    out = reader.decision(plan, [row])
    assert out.left == 0 and out.right == 1 and out.word is None
    assert out.probability == pytest.approx(1 / (1 + law.WORDS))
    k[1:3] += 1
    assert reader.decision(plan, [row]).word == 0
    with pytest.raises(ValueError):
        reader.decision(plan, [row], np.ones(2) * 0.5)
    with pytest.raises(ValueError):
        reader.decision(plan, [row], np.zeros(1))


def test_live_and_fit_prefixes_agree():
    rng = np.random.default_rng(2)
    n = 391
    previous = rng.random(n)
    previous /= previous.sum()
    logits = rng.normal(size=(3, law.SLOTS))
    who = np.arange(n) % 3
    change = reader.transition(previous, logits, who)
    z = law.move(
        torch.as_tensor(previous[None, :]),
        torch.tensor([n]),
        torch.tensor([0, 0, 0]),
        torch.arange(n)[None, :].expand(3, -1),
        torch.as_tensor(logits),
    ).numpy()
    assert np.max(np.abs(z[who, np.arange(n)] - change)) < 1e-12
