from itertools import product
from math import isclose
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from radial import stream_open_sign as op
from research import train_stream_open_sign as fit


def cos(x, z):
    return float(np.dot(x, z) / np.linalg.norm(z))


def test_exact_codewords():
    # Exhaust every ternary pattern of amplitudes as well as negative tones, ties, zeros.
    choices = np.array(list(product([-7, -5, -3, -1, 1, 3, 5, 7], repeat=4)), np.float64)
    rng = np.random.default_rng(843010)
    for a in [*product([0, 1, -2, 3], repeat=4), *rng.normal(size=(32, 4))]:
        x = np.asarray(a, dtype="f4")
        if not x.any():
            continue
        y = op.optimal_octaves(x)
        best = np.max((choices @ x) / np.linalg.norm(choices, axis=1))
        assert isclose(cos(x.astype(float), y), best, rel_tol=2e-12)
    # Normalizing to float before the sweep would lose these least significand bits.
    tiny = np.nextafter(np.float32(0), np.float32(1))
    assert list(op.optimal_octaves(np.array([-3, 1, 7]) * tiny)) == [-3, 1, 7]
    assert list(op.optimal_octaves([0, -1])) == [1, -7]
    for a in ([], [0], [1, np.nan], [np.inf], [1.0, -np.inf]):
        with pytest.raises(ValueError):
            op.optimal_octaves(a)


def test_storage_and_anonymous_addition():
    rng = np.random.default_rng(412)
    x = op.unit(rng.normal(size=(8, 128)))
    data = op.pack(x)
    assert data.shape == (8, 48) and data.dtype == np.uint8
    assert np.array_equal(op.unpack_codes(data.tobytes()), np.stack([op.optimal_octaves(r) for r in x]))
    directions = op.decode(data)
    assert np.min(np.sum(x * directions, 1)) > 0.965
    bank = op.Dictionary.enroll([x[i : i + 1] for i in range(7)])
    larger = op.Dictionary.enroll([x[i : i + 1] for i in range(8)])
    assert bank.codes == larger.codes[: 7 * 48]
    assert larger.read(x[-1], 0.99).slot == 7 and larger.read(x[-1], 0.99).qualified
    ambiguous = op.Dictionary.enroll([[x[0]], [x[0]]])
    assert ambiguous.read(x[0], 0.7).slot == 0 and not ambiguous.read(x[0], 0.7).qualified
    with pytest.raises(ValueError):
        op.Dictionary.enroll([[]])
    with pytest.raises(ValueError):
        larger.read(np.zeros(128), 0.5)


def test_partner_schedule_and_rejection():
    y = np.array([1, 2, 2, 3, 3, 3, 9], np.int32)
    plan = fit.schedules(y, 12, 9)
    assert np.array_equal(plan, fit.schedules(y, 12, 9))
    i, j, k = np.split(plan, [192, 384], axis=1)
    assert plan.shape == (9, 480) and np.max(k) < 12
    assert np.array_equal(y[i], y[j])
    assert np.all((i == j) == np.isin(y[i], [1, 9]))
    assert sorted(i[0, :7].tolist()) == list(range(7))


def test_pair_duplicates_and_gradients():
    torch.manual_seed(35)
    labels = torch.tensor([7, 2, 7, 8])
    x = torch.randn(4, 5, requires_grad=True, dtype=torch.float64)
    z = F.normalize(x)
    a = z[[1, 0, 3, 2]]
    b = labels[[1, 0, 3, 2]]
    loss = fit.pair_loss(z, a, labels, b)
    same = labels[:, None] == b[None, :]
    mat = (16 * z @ a.T).exp()
    expected = -0.5 * sum(torch.log((mat * same).sum(j) / mat.sum(j)).mean() for j in (0, 1))
    torch.testing.assert_close(loss, expected)
    left = torch.autograd.grad(loss, x, retain_graph=True)[0]
    right = torch.autograd.grad(expected, x)[0]
    torch.testing.assert_close(left, right)
    all_same = torch.zeros_like(labels)
    assert fit.pair_loss(z, a, all_same, all_same) == 0


def test_query_and_training_margin():
    torch.manual_seed(7)
    model = fit.Training(18)
    assert 1e6 < sum(p.numel() for p in model.eye.parameters()) < 2e6
    x = torch.randint(0, 255, (4, 48, 48), dtype=torch.uint8)
    z, k = model.eye.eval().see(x)
    assert z.shape == (4, 128) and k.shape == (4, 9)
    z = z.clone().requires_grad_()
    labels = torch.tensor([5, 3, -100, 17])
    sim, logits = fit.margin_scores(z, model.table, labels)
    adjustment = torch.zeros_like(sim)
    adjustment[[0, 1, 3], [5, 3, 17]] = -0.08
    torch.testing.assert_close(logits, 36 * (sim + adjustment))
    F.cross_entropy(logits, labels).backward()
    assert torch.all(z.grad[2] == 0)
    assert torch.isfinite(model.table.grad).all()
    with pytest.raises(ValueError):
        model.eye.read_ink(np.zeros((31, 53)))


def test_disturb_repeatable():
    ink = torch.rand((8, 1, 48, 48))
    g = fit.mesh("cpu")
    torch.manual_seed(4)
    x = fit.disturb(ink, g)
    torch.manual_seed(4)
    y = fit.disturb(ink, g)
    assert x.shape == ink.shape and not torch.equal(x, ink)
    assert torch.equal(x, y) and (x <= 1).all() and (x >= 0).all()


def synthetic_bank():
    rng = np.random.default_rng(13)
    kinds = 67
    stable = np.arange(kinds) % 2 == 0
    sizes = 1 + np.arange(kinds) % 7
    sizes[5] = 2
    offsets = np.cumsum(np.r_[0, sizes])
    items = rng.permutation(offsets[-1])
    return dict(classes=np.arange(kinds), novel=~stable, offsets=offsets, items=items)


def test_fixed_groups_and_source_summation():
    from research.emit_stream_open_sign import groups, row_indices, centers

    bank = synthetic_bank()
    chunks = groups(bank["novel"])
    assert list(map(len, chunks)) == [17, 16]
    x = op.unit(np.random.default_rng(488).normal(size=(len(bank["items"]), 128)))
    for k in (1, 5, len(x)):
        ids, slots = row_indices(bank, k)
        counts = np.diff(bank["offsets"])
        count = np.where(bank["novel"], np.minimum(k, counts), counts)
        assert np.array_equal(count, np.bincount(slots))
        calc = np.stack([op.unit(x[ids[slots == j]]).astype(np.float64).sum(0) for j in bank["classes"]])
        assert np.array_equal(centers(x, bank, k), calc.astype(np.float32))


def test_overlap_by_true_support_slot():
    from research.emit_stream_open_sign import comparison, groups

    bank = synthetic_bank()
    rng = np.random.default_rng(19)
    work = rng.integers(0, 2, (len(bank["items"]), 73))
    data = rng.integers(0, 2, (62, 73))
    data[0] = 1
    data[1] = 0
    report = comparison(
        torch.tensor(data, dtype=torch.float16), torch.tensor(work, dtype=torch.float16), bank
    )
    overlaps = 2 * (data @ work.T) / (data.sum(1)[:, None] + work.sum(1))
    idx = bank["items"]
    new = np.flatnonzero(bank["novel"])
    for k in [1, 5]:
        scores = []
        for j in range(len(bank["classes"])):
            i, h = bank["offsets"][j : j + 2]
            if j in new:
                h = min(i + k, h)
            scores.append(overlaps[:, idx[i:h]].max(1))
        mat = np.column_stack(scores)
        assert np.array_equal(report[f"all{k}"], mat.argmax(1))
        assert np.array_equal(report[f"new{k}"], new[mat[:, new].argmax(1)])
        for j, subset in enumerate(groups(bank["novel"])):
            assert np.array_equal(report[f"local{k}"][:, j], subset[mat[:, subset].argmax(1)])
