from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from equisymbol.visual_dialogue import accepted_ink as m, conditional_ink as field
from research.bilingual_evidence import metrics
from research.accepted_ink import fit, observe, targets, study as s


def test_risk_and_reference():
    logits = torch.tensor(
        [[0.2, 0.9, 0.1, -0.5], [0.0, 1.0, -0.8, 3.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    valid = torch.tensor([[True, True, False, True], [True, True, True, False]])
    hits = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.float64)
    for name in m.NAMES:
        result = fit.objective(name, logits, hits, valid)
        expected = []
        for x, h, v in zip(logits, hits, valid, strict=True):
            terms = x[v]
            w = h[v]
            if name == "binary":
                expected.append(
                    (
                        -torch.log(
                            torch.where(w > 0, terms.sigmoid(), (-terms).sigmoid())
                        )
                    ).sum()
                )
            else:
                score = torch.cat([terms, x.new_zeros(1)]).log_softmax(0)
                weights = torch.cat([w, x.new_tensor([0.5])])
                expected.append(
                    -(score * weights).sum()
                    / (weights.sum() if name == "normalised" else 1)
                )
        torch.testing.assert_close(
            result, torch.stack(expected), rtol=1e-12, atol=1e-12
        )
        (grad,) = torch.autograd.grad(result.sum(), logits)
        assert grad[~valid].abs().max() == 0 and (grad[1][valid[1]] > 0).all()
    for name in m.NAMES:
        for z in (-2000.0, -1.0, 0.0, 0.2, 2000.0):
            assert (m.estimate(name, z) > 0.5) == (z > 0)


def test_dependence_and_reference_loss():
    # Ten redundant sites for the common answer. No sampling is needed.
    k = 5
    amounts = torch.tensor(
        [[1.0] * (2 * k) + [0.0], [0.0] * (2 * k) + [1.0]], dtype=torch.float64
    )
    rate = torch.tensor([k / (k + 1), 1 / (k + 1)], dtype=torch.float64)
    truth = rate @ amounts
    valid = torch.ones_like(amounts, dtype=torch.bool)
    for name in ("reference", "normalised"):
        w = rate if name == "reference" else rate / (amounts.sum(1) + 0.5)
        z = ((w @ amounts) / (0.5 * w.sum())).log().requires_grad_()
        loss = rate @ fit.objective(name, z.expand(2, -1), amounts, valid)
        (grad,) = torch.autograd.grad(loss, z)
        assert grad.abs().max() < 1e-10
        if name == "reference":
            torch.testing.assert_close(0.5 * z.exp(), truth)
            assert z[0] > 0 and z[-1] < 0
        else:
            assert z[0] < 0 and z[-1] > 0


def test_mapping_replay_and_batched_updates(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(458)
    s.c.verify(s.PINS)
    photo = Image.new("RGB", (149, 107), "white")
    ImageDraw.Draw(photo).text((51, 55), "Four", fill="#0f301b")
    grey, chroma, paper = field.photograph(photo)
    net = field.Model().eval()
    strips = np.full((1, 3, field.g.H, field.g.W), 255, np.uint8)
    strips[0, 0, 2:11, 43:56] = 37
    pixels = torch.as_tensor(paper)[None]
    with torch.inference_mode():
        seen = net.page(
            torch.as_tensor(grey)[None], torch.as_tensor(chroma)[None], pixels
        )
        cue = net.observe(seen, torch.as_tensor(strips), "question")
        raw, total = observe.pack(seen, cue, [photo.size], pixels)
    valid = np.flatnonzero(raw["box"][0, :, 0] >= 0)
    i = valid[59]
    assert total == len(valid)
    region = raw["box"][0, i]
    current = dict(size=photo.size, rectangle=metrics.quad(region))
    x, y, _, _ = targets.example(current, raw[0], paper, audit=True)
    assert x.shape == (80, 80, 24) and y[i] and y.shape == (6400,)
    assert (
        x[..., 0].sum() == total
        and x[..., 15].max() == 0
        and 0 <= x[..., 17].max() <= 1
    )
    a = torch.tensor(np.stack([x] * 2))
    b = torch.tensor(np.stack([y] * 2))
    owned = Counter()
    converted = tmp_path / "inputs.f16"
    a.numpy().tofile(converted)
    new = fit.matrix(converted, s.c.sha(converted), "<f2", a.shape, "cpu")
    torch.testing.assert_close(new, a)
    state = []
    for name in m.NAMES:
        weights, doc = fit.train(name, new, b, torch.tensor([[0, 1], [1, 0]]))
        assert doc["steps"] == 2 and doc["exposures"] == 4
        own = tmp_path / name
        own.write_bytes(weights)
        reloaded = m.load(own, doc["weights"])
        assert sum(p.numel() for p in reloaded.parameters()) == 19329
        choice = m.action(name, reloaded(a).detach()[0].numpy(), valid)
        assert choice["site"] == int(valid[choice["choice"]])
        assert 0 <= choice["forecast"] <= 1
        owned[doc["initializer"]] += 1
        state.append(doc["weights"])
    assert len(owned) == 1 and len(set(state)) == 3


def test_rotated_targets_and_boundaries():
    rng = np.random.default_rng(1200462)
    for i in range(23):
        lo = rng.integers(0, 60, (i + 3, 2))
        b = np.column_stack((lo, lo + rng.integers(3, 52, (len(lo), 2))))
        y = rng.integers(2, 80, 8).tolist()
        expected = np.array([metrics.overlap(x, y)[0] >= 0.5 for x in b])
        observed, _ = targets.accepted(b, y)
        assert np.array_equal(expected, observed)
    exact = np.array([[1, 1, 3, 3], [10, 11, 12, 13]])
    correct, _ = targets.accepted(exact, [1, 1, 5, 1, 5, 3, 1, 3])
    assert list(correct) == [True, False]
    with pytest.raises(ValueError):
        m.features(
            (6, 4), [0, 0, 640, 640], np.array([0, 1]), exact, np.zeros(2), np.zeros(2)
        )
    assert fit.rate(150, 3636) == 0.001 and fit.rate(3636, 3636) == 0.00005
