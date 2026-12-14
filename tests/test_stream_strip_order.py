import itertools

import torch
import pytest
from radial import stream_strip_order as slope
from test_stream_written_page import page, pen, tiny, Sensor, glyphs


@pytest.mark.parametrize("s", [-1, 0, 1])
def test_every_endpoint(s):
    g = torch.Generator().manual_seed(984)
    x = torch.randint(256, (2, 17, 256), generator=g, dtype=torch.uint8)
    p = slope.Prefix(x, s)
    a, b = zip(*itertools.combinations_with_replacement(range(17), 2), strict=True)
    a, b = torch.tensor([a, a[::-1]]), torch.tensor([b, b[::-1]])
    y = p.summary(a, b)
    values = []
    for i in range(2):
        row = []
        for j, k in zip(a[i].tolist(), b[i].tolist(), strict=True):
            raw = x[i, j : k + 1]
            ink = slope.single(raw, s)
            if len(raw) >= 4 and s:
                n = len(raw)
                w = torch.tensor([4 * n + s * (2 * t + 1 - n) for t in range(n)], dtype=torch.int64)
                score = (w[:, None] * raw.long()).sum(0)
                assert torch.equal(ink[1], (score.double() / (255 * 4 * n * n)).float())
            row.append(ink)
        values.append(torch.stack(row))
    assert torch.equal(y, torch.stack(values))
    if s == 0:
        assert torch.equal(y, pen.summarize(x, a, b))


def test_only_two_unequal_marks():
    # All binary stripes of lengths 4 to 9, all interior transpositions.
    tested = 0
    for n in range(4, 10):
        rows = torch.tensor(list(itertools.product((0, 1), repeat=n)), dtype=torch.uint8)
        for j, k in itertools.combinations(range(1, n - 1), 2):
            exists = rows[:, j] != rows[:, k]
            w = 4 * n + 2 * torch.arange(n) + 1 - n
            other = rows.clone()
            other[:, [j, k]] = other[:, [k, j]]
            diff = ((rows.long() - other.long()) * w).sum(1)
            assert torch.equal(diff, 2 * (k - j) * (rows[:, k].long() - rows[:, j]))
            assert torch.equal(diff != 0, exists)
            tested += sum(exists).item()
    assert tested > 5000
    x = torch.tensor([0, 255, 2, 4, 10, 1], dtype=torch.uint8)[:, None].expand(-1, 256)
    y = x[[0, 2, 1, 3, 4, 5]]
    assert torch.equal(slope.single(x, 0), slope.single(y, 0))
    for s in (-1, 1):
        assert not torch.equal(slope.single(x, s), slope.single(y, s))


def test_invisible_reversal_and_rounding():
    # 3*(0-1)+(3-0)=0.
    x = torch.tensor([0, 0, 3, 0, 1, 0], dtype=torch.uint8)[:, None].expand(-1, 256)
    assert not torch.equal(x, x.flip(0))
    for w in (-1, 0, 1):
        assert torch.equal(slope.single(x, w), slope.single(x.flip(0), w))
    ink = torch.full((4096, 256), 255, dtype=torch.uint8)
    ink[1750, 100] = 254
    rev = ink.clone()
    rev[[1750, 1751]] = rev[[1751, 1750]]
    assert torch.equal(slope.single(ink, 1), slope.single(rev, 1))


def test_largest_positions_and_guards():
    x = torch.full((1, 4096, 256), 255, dtype=torch.uint8)
    p = slope.Prefix(x, 1)
    q = p.summary(torch.tensor([[0, 4092]]), torch.tensor([[4095, 4095]]))
    assert (q == 1).all()
    with pytest.raises(ValueError):
        slope.Prefix(x, True)
    with pytest.raises(ValueError):
        slope.Prefix(x.float(), 1)
    with pytest.raises(ValueError):
        slope.single(x[0], 3)


def test_public_reentry_and_zero_equivalence():
    front = page.Writer(Sensor().eval(), tiny().eval())
    body = glyphs()
    source = page.Page.query(body, passage=page.Folio(body.cells * 6))
    regular = front.write(source, maximum=8)
    assert slope.write(front, source, slope=0, maximum=8) == regular
    prev = page.Fragment(page.Folio(body.cells * 4).strip_labels(), False)
    results = slope.write(front, source, slope=1, prefix=(prev,), maximum=6)
    assert results and len(results.decisions.events) <= 6
