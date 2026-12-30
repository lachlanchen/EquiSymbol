import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from equisymbol import shared_turns as u
from research.shared_turns import course, roster
from research.shared_turns.study import old


def test_rejections_share_one_unit_not_one_per_view():
    rng = np.random.default_rng(2201)
    for n in [1, 2, 3, 12]:
        rows = rng.normal(size=(n, u.t.EXTRAS)).astype("f4")
        boosted = np.stack([u.unify(z) for z in rows])
        weight = rng.random(n)
        weight /= weight.sum()
        physical = weight @ np.exp(rows.astype(float))
        physical[1 + u.UNKNOWN] += 1
        np.testing.assert_allclose(weight @ np.exp(boosted), physical, rtol=3e-15)


def test_unit_mass_can_change_the_winner_at_a_real_partition():
    plan = u.t.ws.m.windows(1260, 26)
    assert len(plan) > 1
    rows = []
    for v in plan:
        header = np.full(u.t.EXTRAS, -10.0)
        header[1] = math.log(0.9)
        header[1 + u.UNKNOWN] = math.log(0.2)
        n = v.stop - v.first
        cells = np.zeros((n, 4))
        cells[:, 1:3] = -math.log(n)
        rows.append((header, cells))
    assert u.t.decision(plan, rows).word == 0
    actual = u.t.decision(plan, [(u.unify(h), c) for h, c in rows])
    assert actual.word == u.UNKNOWN
    assert actual.probability == pytest.approx(1.2 / (2.1 + 7 * math.exp(-10)))


@pytest.mark.parametrize("symbol", [-2, u.UNKNOWN, -1, 3])
@pytest.mark.parametrize("shared", [False, True])
def test_true_gradient_on_tags_and_on_their_union(symbol, shared):
    # One possible passage start, one view, a single answer. All paths positive.
    h = torch.tensor(
        [0.3, -1.0, -0.9, -0.3, 1.2, -1.0, -1.0, -1.0, -1.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    logits = torch.cat((h, h.new_zeros(1)))
    norm = h.logsumexp(0)[None]
    logz, g = u.log_target(
        norm, h[None, 1:], h[None, :1].flatten(), torch.tensor([symbol]), shared=shared
    )
    loss = (logz - g).sum()
    good = (
        ([3, 9] if shared else [9] if symbol == -2 else [3])
        if symbol in (-2, u.UNKNOWN)
        else ([0] if symbol < 0 else [0, 1 + symbol])
    )
    ref = logits.logsumexp(0) - logits[good].logsumexp(0)
    assert loss.item() == pytest.approx(ref.item())
    exp = torch.autograd.grad(ref, h, retain_graph=True)[0]
    diff = torch.autograd.grad(loss, h)[0]
    torch.testing.assert_close(diff, exp, rtol=2e-14, atol=1e-15)


def test_unequal_cuts_loss():
    law = u.t.law
    span = torch.full((2, 2, law.INTERVAL), law.MASK)
    span[:, 0, 0] = 0
    span[1, 1, 0] = 0
    word = torch.zeros(2, law.WORDS)
    word[:, u.UNKNOWN] = torch.tensor([math.log(3), 0])
    v = SimpleNamespace(
        span=span,
        language=torch.zeros(2, 2),
        first=torch.zeros(2),
        word=word,
        location=torch.zeros(2, 2),
        legal=torch.tensor([[True, False], [True, True]]),
    )
    y = (
        torch.log(torch.tensor([1 / 3, 2 / 3])),
        torch.tensor([[0, 1]]),
        torch.tensor([[-1], [-1]]),
        torch.tensor([1]),
    )
    labels = torch.tensor([[-1, -1, -2, 2]])
    loss = u.objective(v, y, labels, shared=True)
    assert loss[0, 0].item() == pytest.approx(
        math.log((7 + 5 / 3 + 1 + 1) / (5 / 3 + 1))
    )
    assert u.objective(v, y, labels, shared=False)[0, 0] > loss[0, 0]


def test_no_mismatched_or_distant_previous_question():
    e = dict(qas=[dict(id=i, question=str(i)) for i in range(6)], index=[41, 2])
    records = [
        dict(
            collection="QuAC",
            id=old.key("en", "train", 41, 2, i, str(i)),
            question=str(i),
        )
        for i in (0, 1, 3, 4, 5)
    ]
    raw = [v.copy() for v in records]
    stats = course.append_history(records, [e])
    assert [r["question"] for r in records] == ["0", "0 1", "3", "3 4", "4 5"]
    assert stats["skipped_previous"] == 1
    assert course.append_history(raw, [e], limit=2)["long"] == 3
    with pytest.raises(ValueError):
        course.append_history(records, [e])


def test_whole_page_exchange_preserves_questions_and_language():
    rows = [dict(i=i, lang=["zh", "en"][i % 2], passage=i) for i in range(6)]
    roster.assign(rows)
    assert [r["donor"] for r in rows] == [2, 3, 4, 5, 0, 1]
    with pytest.raises(ValueError):
        roster.assign(rows[:3])


def test_manifest_rejects_alias_and_extra_policy():
    with pytest.raises(ValueError):
        u.Release("tagged", "a" * 64, ["b" * 64] * 8, "c" * 64, "d" * 64)
    with pytest.raises(ValueError):
        u.Release(
            "implicit", "a" * 64, [str(i) * 64 for i in range(8)], "c" * 64, "d" * 64
        )
