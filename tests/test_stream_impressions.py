from itertools import combinations
import torch
import pytest

from radial import stream_impressions as ink
from research import reserve_stream_impressions as panel


def test_codes():
    torch.set_num_threads(1)
    for p, n in [(3, 9), (5, 22), (223, ink.SIZE)]:
        addresses = ink.symbols(n, p)
        for a, b in combinations(range(4), 2):
            assert len((p * addresses[:, a] + addresses[:, b]).unique()) == n
        for i in {0, 1, n // 2, n - 1}:
            base = addresses[i].tolist()
            assert ink.recover(base, n=n, base=p) == i
            for a, b in combinations(range(4), 2):
                v = base.copy()
                v[a] = v[b] = None
                assert ink.recover(v, n=n, base=p) == i
            for j in range(4):
                v = base.copy()
                v[j] = (v[j] + 1) % p
                assert ink.recover(v, n=n, base=p) == i
    with pytest.raises(ValueError):
        ink.recover([0, 0, None, None], n=8, base=4)
    with pytest.raises(ValueError):
        ink.recover([0, 0, True, 0])
    with pytest.raises(ValueError):
        ink.recover([None, 0, None, None])
    with pytest.raises(ValueError):
        ink.recover([2, 2, None, None], n=7, base=3)


def test_normalized_probabilities_and_pullback():
    # Evaluate every image individually, then differentiate the observed
    # posterior and compare to the four posterior marginal histograms.
    torch.manual_seed(55)
    for p, n in [(3, 9), (5, 22)]:
        code = ink.symbols(n, p)
        choice = torch.tensor([1, n - 1, 2])
        x = torch.randn(3, 4, p, dtype=torch.float64, requires_grad=True)
        rows = ink.mode_score(x, code)
        expected = torch.stack([sum(x.detach()[:, d, u[d]] for d in range(4)) for u in code], -1)
        assert torch.equal(rows.detach(), expected)
        logp = rows.log_softmax(1)
        p0 = x.detach().softmax(-1)
        weight = torch.stack(
            [torch.prod(torch.stack([p0[:, d, u[d]] for d in range(4)]), 0) for u in code], 1
        )
        assert (weight.sum(1) < 1).all()
        prob = weight / weight.sum(1, keepdim=True)
        torch.testing.assert_close(logp.exp(), prob, rtol=1e-13, atol=1e-13)
        (-logp.gather(1, choice[:, None]).sum()).backward()
        derivatives = torch.zeros_like(x)
        for i in range(n):
            for d in range(4):
                derivatives[:, d, code[i, d]] += prob[:, i] - (choice == i).double()
        torch.testing.assert_close(x.grad, derivatives, rtol=1e-13, atol=1e-13)


def test_same_picture_is_one_class():
    source = torch.arange(256, dtype=torch.uint8)
    data = torch.stack([source, source.roll(1), source, source.roll(2), source])
    bank, mapto = ink.Images.compile(data)
    assert bank.tiles.shape == (3, 256)
    assert mapto[0] == mapto[2] == mapto[4]
    assert torch.equal(bank.tiles[mapto], data)
    assert torch.equal(ink.Images.compile(data.flip(0))[0].tiles, bank.tiles)
    with pytest.raises(ValueError):
        ink.Images(bank.tiles.flip(0))
    with pytest.raises(ValueError):
        ink.Images(data)


def test_same_front_and_tie():
    torch.manual_seed(6)
    compact = ink.Sharpen("compact", 13, 5)
    torch.manual_seed(6)
    dense = ink.Sharpen("dense", 13, 5)
    for a, b in zip(compact.features.parameters(), dense.features.parameters(), strict=True):
        assert torch.equal(a, b)
    batch = torch.randint(256, (13, 256), dtype=torch.uint8)
    bank, _ = ink.Images.compile(batch)
    painted = ink.pack(batch[None])
    for m in (dense, compact):
        loss = -m.probabilities(batch).diagonal().mean()
        loss.backward()
        for p in m.parameters():
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        with pytest.raises(ValueError):
            ink.Printer(m, bank)
        m.eval()
        results = ink.Printer(m, bank).apply(painted)
        assert results.original == painted
        assert torch.equal(
            ink.read_sheet(results.printed).reshape(-1, 256), bank.tiles[list(results.addresses)]
        )
        with torch.no_grad():
            for x in m.parameters():
                x.zero_()
        uniform = ink.Printer(m, bank).apply(painted)
        assert uniform.addresses == (0,) * 13
        assert torch.allclose(torch.tensor(uniform.logp).exp(), torch.full((13,), 1 / 13))


def test_real_sizes():
    with torch.device("meta"):
        compact = ink.Sharpen("compact").sizes()
        full = ink.Sharpen("dense").sizes()
    assert full["features"] == compact["features"] and full["classifier"] == 48348 * 257
    assert compact["classifier"] == 4 * 223 * 257
    assert full["total"] > 20 * compact["total"]


def test_positions_are_separated():
    text = ("图形与声音同样可以表达思想。Memory and form ") * 7
    rank = panel.tag("collection", 10)
    holes = panel.intervals(text, rank)
    assert holes == sorted(set(holes)) and len(holes) == 16
    assert all(text[i].isalnum() for i in holes)
    assert panel.intervals(" " * 384, rank) is None
