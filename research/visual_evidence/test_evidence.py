from fractions import Fraction
import math
import random
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from equisymbol import evidence as e
from .calibrate import select


def fields(cases):
    sizes = torch.tensor(cases)
    width = e.INTERVAL
    times = max(i + j for i, j in cases) + 3
    raw = torch.full((len(sizes), times * width), -math.inf, dtype=torch.float64)
    valid = []
    for i, (question, n) in enumerate(cases):
        allowed = [
            start * width + stop - start - 1
            for start in range(n)
            for stop in range(start + 1, min(start + width, n) + 1)
        ]
        valid.append(allowed)
        raw[i, question * width + torch.tensor(allowed)] = 0.0
    return sizes, valid, raw


def test_band_limits():
    sizes, legal, scores = fields([(6, n) for n in (1, 3, 95, 96, 97, 954)])
    assert e.count(sizes).tolist() == list(map(len, legal))
    summary = e.summarize(scores, sizes).tolist()
    for row, addresses in zip(summary, legal, strict=True):
        record = e.validate(row, 6, scores.size(1) // 96)
        assert record.start == 0 and record.stop == 1
        assert record.missing_probability == pytest.approx(0.5)
        assert math.exp(record.evidence) == pytest.approx(1 / len(addresses))
    sizes, legal, scores = fields([(2, 7)])
    scores[0, 2 * 96 + legal[0][-1]] = 4
    record = e.validate(e.summarize(scores, sizes)[0].tolist(), 2, 9)
    assert (record.start, record.stop) == (6, 7)


@pytest.mark.parametrize("empty", [False, True])
def test_loss_against_joint_gradient(empty):
    cases = [(2, 4), (3, 5), (4, 1), (5, 6)]
    sizes, legal, scores = fields(cases)
    z = (
        scores + torch.randn(scores.size(), generator=torch.Generator().manual_seed(91))
    ).requires_grad_(True)
    y = torch.tensor([[0, -1], [-1, -1], [0, -1], [97, 192]])
    absent = (y < 0).all(1)
    losses = e.risks(z, sizes, y, absent, empty=empty)
    ref = []
    for i, ((q, _), allow, labels) in enumerate(zip(cases, legal, y.tolist(), strict=True)):
        rows = z[i, q * 96 + torch.tensor(allow)] - math.log(len(allow))
        probs = torch.cat([rows.new_zeros(1), rows]).softmax(0) if empty else rows.softmax(0)
        if absent[i]:
            loss = -probs[0].log() if empty else rows.sum() * 0
        else:
            loss = -sum(probs[int(empty) + allow.index(k)] for k in labels if k >= 0).log()
        ref.append(loss)
    ref = torch.stack(ref)
    torch.testing.assert_close(losses, ref)
    gradients = [torch.autograd.grad(t.sum(), z)[0] for t in (ref, losses)]
    torch.testing.assert_close(*gradients)
    assert gradients[1].isfinite().all()
    if not empty:
        assert not gradients[1][1].any()
        torch.testing.assert_close(e.risks(z + 17, sizes, y, absent, empty=False), losses)
    else:
        assert gradients[1].sum(1)[1] > 0 and gradients[1].sum(1)[3] < 0


def test_reject_label_mismatch():
    s, _, z = fields([(1, 2)])
    for y, no in (
        ([0], True),
        ([-1], False),
        ([0, 0], False),
        ([192], False),
        ([97], False),
        ([-2], True),
    ):
        with pytest.raises(RuntimeError):
            e.risks(z, s, torch.tensor([y]), torch.tensor([no]))
    for r in [(96.1, -0.1, 0, 0.1), (96, 0, 1, 0), (0, 0, 0, 0), (97, math.inf, 0, 0), (192, 0, 0, 0)]:
        with pytest.raises(ArithmeticError):
            e.validate(r, 1, 2)


def test_empty_is_not_placeholder():
    from equisymbol.uncertain_page import Field

    im = Image.new("L", (9, 5), 255)
    im.putpixel((5, 2), 0)
    obs = SimpleNamespace(
        field=Field(im, np.array([[0, 0, 4, 5], [4, 0, 9, 5]]), np.array([-1, -1]), np.ones(2), ())
    )
    policy = e.Policy("evidence", 0.0)
    missing = policy.choose(obs, e.Scores(1, 2, -1.0, -2001.0, -2000.0))
    assert missing.answer is None and missing.stop == "no_evidence" and missing.probability_missing == 1
    accepted = policy.choose(obs, e.Scores(1, 2, -1.0, 0.0, 1.0))
    assert accepted.stop == "quoted" and accepted.answer.boxes == [[4, 0, 9, 5]]
    assert accepted.answer.visual.cells == accepted.answer.evidence.cells
    assert (
        e.Policy("always", None).choose(obs, e.Scores(1, 2, -1.0, -2.0, -1.0)).probability_missing
        is None
    )
    with pytest.raises(ValueError):
        e.Policy("evidence", math.nan)


def test_global_cut_exact_ties_and_retention():
    rng = random.Random(624)
    for rep in range(80):
        rows = []
        minimum = Fraction(rep % 11, 10)
        for language in ("en", "zh"):
            for absent in (True, False):
                for _ in range(rng.randint(1, 31)):
                    rows.append(
                        (language, rng.randrange(-6, 3), absent, not absent and rng.random() < 0.47)
                    )
        cuts = {r[1] for r in rows}
        possible = []
        for cut in cuts | {math.nextafter(max(cuts), math.inf)}:
            score = Fraction()
            successes = 0
            for k in ("en", "zh"):
                pos = [r for r in rows if r[0] == k and not r[2]]
                neg = [r for r in rows if r[0] == k and r[2]]
                ok = sum(1 for r in pos if r[1] >= cut and r[3])
                if ok < minimum * sum(r[3] for r in pos):
                    break
                successes += ok
                score += Fraction(ok, len(pos)) + Fraction(sum(r[1] < cut for r in neg), len(neg))
            else:
                possible.append((score / 4, successes, cut))
        obj, _, cut = max(possible)
        result = select(rows, minimum=minimum)
        assert (result["threshold"], result["utility"]) == (cut, float(obj))
        assert result == select(reversed(rows), minimum=minimum)
