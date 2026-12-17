"""The open-site contraction can merge both endpoints. Compare exhaustive laws and gradients."""

from __future__ import annotations
from itertools import product
import numpy as np
import torch
from . import transport as t, course as c


def test_address_exhaustive():
    n, w = 7, 4
    for bits in product((0, 1), repeat=n - 1):
        f = [0, *np.cumsum(bits)]
        mask = torch.zeros(n, w, dtype=torch.float64)
        x = mask.clone()
        for i in range(n):
            for j in range(i, min(n, i + w)):
                weight = 1 + i + j
                mask[i, j - i] = weight
                x[f[i], f[j] - f[i]] += weight
        ids = t.endpoints(torch.tensor([f]), w)
        moved = t.transfer(mask.flatten()[None], ids)
        assert torch.equal(moved, x.flatten()[None]) and moved.sum() == mask.sum()


def test_complete_gradient():
    torch.manual_seed(617200)
    n, w = 5, 3
    positions = torch.tensor([0, 0, 1, 2, 2])
    old = torch.randn((n, w), dtype=torch.float64)
    new = torch.randn_like(old, requires_grad=True)
    rep = torch.randn((n, 4), dtype=old.dtype)
    vectors = torch.stack([rep[positions == j].mean(0) for j in range(3)])
    shifted = t.features(rep[None], positions[None], torch.ones(1, n, dtype=torch.bool))
    assert torch.allclose(shifted[0, :3], vectors)

    def probabilities(score, sites):
        loc = torch.arange(n)[:, None] + torch.arange(w)[None]
        return score.masked_fill(loc >= sites, -torch.inf).flatten().log_softmax(-1)

    p, q = probabilities(old, n), probabilities(new, 3)
    law = t.transfer(p.exp()[None], t.endpoints(positions[None], w))
    joint = t.discrepancy(q[None], law, shifted, w) + t.kl(q[None], law, 1)
    baseline = 0.0
    result = torch.zeros(24, dtype=old.dtype)
    for a in range(3):
        for z in range(a, 3):
            addr = a * w + (z - a)
            allowed = [
                i * w + (j - i)
                for i in range(n)
                for j in range(i, min(i + w, n))
                if positions[i] == a and positions[j] == z
            ]
            mass = p[allowed].exp().sum()
            x, y = vectors[a], vectors[z]
            result = result + (q[addr].exp() - mass) * torch.cat((x, y, torch.outer(x, y).flatten()))
            if allowed:
                baseline = baseline + mass * (mass.log() - q[addr])
    ref = baseline + result.square().sum() / 3
    d = torch.autograd.grad(joint, new, retain_graph=True)[0]
    g = torch.autograd.grad(ref, new)[0]
    assert torch.allclose(joint, ref, atol=1e-12, rtol=1e-12)
    assert torch.isfinite(d).all() and torch.allclose(g, d, atol=1e-12, rtol=1e-12)


def test_set_and_probability_are_different():
    pi = np.array([0, 1, 1, 1, 2, 3])
    gold = [97, 192, 288, 384, 480]
    assert list(c.carry(gold, pi)) == [96, 192, 288]
    probs = torch.tensor([[0.1, 0.2, 0.3, 0.15, 0.1, 0.15]])
    total = t.transfer(probs, t.endpoints(torch.tensor([pi.tolist()]), 1))
    assert torch.allclose(total, torch.tensor([[0.1, 0.65, 0.1, 0.15, 0.0, 0.0]]))


def test_substitute_diversions():
    page = np.arange(1, 16, dtype=np.uint16)
    samples = np.arange(1, 400)
    draw, pics, _ = c.streams()
    spans = c.regions(page, 0, [[99], [960]], draw)
    new, visible, mapping = c.substitute(page, spans, samples, pics)
    assert len(spans) == 4 and len(new) < len(page)
    assert np.array_equal(visible[visible != 0], new[visible != 0])
    assert np.unique(new[~np.isin(new, page)]).size == 4
    assert mapping[1] == mapping[4] and mapping[0] == 0 and mapping[-1] == len(new) - 1


def test_absent_legality():
    old = torch.tensor([[0.2, 0.3, 0.5, 0.0]])
    new = torch.tensor([[0.0, 0.0, -torch.inf, -torch.inf]])
    assert torch.isinf(t.kl(new, old, 2.0)).all()


def test_both_networks_and_three_updates():
    from types import SimpleNamespace
    from . import train as k
    from research.evidence_geometry import learning
    from equisymbol.phrase_reader import Field

    torch.manual_seed(113)
    torch.set_num_threads(1)
    teacher = k.EvidenceReader(128, 12).eval().requires_grad_(False)
    student = k.EvidenceReader(128, 4)
    with torch.no_grad():
        for model in (teacher, student):
            for p in model.parameters():
                if p.ndim == 1:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02)

    def field(length):
        m = torch.arange(16)[None, :].expand(2, -1)
        return Field(
            (m + 5).masked_fill(m >= length, 1),
            m,
            torch.randn((2, 16, 384)),
            torch.rand(2, 16, 18),
            torch.tensor([[3, length - 3], [3, length - 3]]),
        )

    original, edited = field(14), field(10)
    pi = torch.tensor([0, 1, 2, 3, 4, 4, 4, 5, 6, 7, 8, 8, 8, 9, 0, 0])[None].repeat(2, 1)

    def batch(i, altered):
        gold = torch.tensor([[98], [674]])
        if altered:
            return original, edited, torch.tensor([[96], [480]]), 1, torch.ones(2), pi
        return original, original, gold, 1, torch.ones(2), None

    course = SimpleNamespace(batch=batch, sequence=[0, 1])
    assert k.check_batch(course, 1)["new"] == 20
    weights = k.base.optimizer(student)
    before = k.signature(teacher)
    for name in k.ARMS:
        info = k.summary(k.learn(name, student, teacher, weights, course, 1))
        assert info["loss"] > 0 and info["norm"] > 0
        assert (info["hidden"] > 0) == (name == "predict")
    assert k.signature(teacher) == before and learning.PAIR == 0.25


def test_controls_retention_and_predictive_credit():
    from . import grade as g

    regular = []
    signs = []

    def hit(success):
        return dict(located=success, exact=success, failed=False, transcribed=False, changed=True)

    for arm in g.r.ARMS:
        for j in range(32):
            key = g.prior.NAMES[j % 4]
            for face in g.VIEWS:
                for q in (0, 1):
                    intact = dict(location=True, spelling=True, failure=False)
                    regular.append(
                        dict(
                            i=j, key=key, arm=arm, face=face, slot=q, asked=intact.copy(), erased=intact
                        )
                    )
                    for mode in g.s.MODES:
                        good = arm == "predict" or arm == "contract" and j % 4 == 0
                        signs.append(
                            dict(
                                arm=arm,
                                i=j,
                                language="en" if j < 16 else "zh",
                                face=face,
                                q=q,
                                mode=mode,
                                possible=True,
                                asked=hit(good),
                                erased=hit(False),
                            )
                        )
    a = g.reduce(signs, regular)["decision"]
    assert a["predictive_benefit"] and a["choice"] == "predict"
    for row in regular:
        if row["arm"] == "predict" and row["face"] == "serif":
            row["asked"]["spelling"] = False
    x = g.reduce(signs, regular)["decision"]
    assert not x["predictive_benefit"] and not x["preserve"]["predict"]
    for row in signs:
        if row["arm"] == "contract":
            row["asked"] = hit(True)
    assert g.reduce(signs, regular)["decision"]["choice"] == "contract"
