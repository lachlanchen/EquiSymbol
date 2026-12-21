"""Independent enumeration of the six rules without scatter or log sums."""

from math import exp, log, isfinite
import torch
from equisymbol import unbound_ink as u
from equisymbol import interval_fibres as k


def fixture(device="cpu"):
    # The question and the padding win if they are allowed into the set.
    owners = torch.tensor([[1, 3, 3, 4, 5, 0], [1, 1, 3, 3, 3, 4]], device=device)
    sizes = torch.tensor([[1, 4], [2, 4]], device=device)
    words = torch.tensor([[0, 3, 2, 7, 8, 9, 2], [0, 3, 2, 8, 9, 2, 1]], device=device)
    x = torch.zeros
    field = k.Field(
        words, owners, x(2, 6, 384, device=device), x(2, 6, 18, device=device), sizes
    )
    g = k.bands(field)
    gen = torch.Generator().manual_seed(77443)
    raw = torch.randn(2, 7, 2, generator=gen)
    raw[:, 1, :] = 11
    raw[:, -1, :] = 17
    a = torch.randn(2, 7 * k.W, generator=gen)
    b = torch.randn(2, 6 * k.W, generator=gen)
    expected = []
    for i in range(2):
        lo, sz = sizes[i].tolist()
        r = owners[i].tolist()
        rows = {}
        for left in range(lo, lo + sz):
            for right in range(left, lo + sz):
                idx = left * k.W + right - left
                rows.setdefault((r[left], r[right]), {})[idx] = exp(float(b[i, idx]))
        prior = {
            (start, t): exp(float(raw[i, start, 0]) + float(raw[i, t, 1]))
            for start, t in rows
        }
        mass = {
            (start, t): exp(float(a[i, start * k.W + t - start])) for start, t in rows
        }
        none = exp(float(raw[i, 0].sum()))
        p = {
            v: (w / sum(part.values())) * mass[h] / sum(mass.values())
            for h, part in rows.items()
            for v, w in part.items()
        }
        j = max(p, key=p.get)
        h = next(start for start, part in rows.items() if j in part)
        occ = sum(prior.values()) / none
        copies = sum(w * len(rows[t]) for t, w in prior.items()) / none
        owner = prior[h] * rows[h][j] / (none * sum(rows[h].values()))
        expected.append(
            [
                j,
                *map(
                    log,
                    [
                        p[j] * occ,
                        max(prior.values()) / none,
                        occ,
                        p[j] * copies,
                        owner,
                        p[j],
                    ],
                ),
            ]
        )
    raw, a, b = [x.to(device) for x in (raw, a, b)]
    score, _ = k.lift(a, b, g)
    index, result = u.compare(raw, a, score, g)
    obs = torch.cat((index[:, None].float(), result), 1).cpu()
    ref = torch.tensor(expected)
    torch.testing.assert_close(obs, ref, rtol=1e-6, atol=2e-6)
    assert (obs[:, 4] > obs[:, 1]).all()
    return obs


def test_enumerate():
    assert torch.isfinite(fixture()).all()


def test_concentration_identity():
    data = fixture()
    for row in data.tolist():
        assert isfinite(row[0])
        assert row[3] >= row[2] and row[3] >= row[1]
        assert abs(row[3] + row[-1] - row[1]) < 1.0e-6


def test_decision():
    values = [dict.fromkeys(u.COMPONENTS, float(i - 10)) for i in range(26)]
    limits, report = u.calibrate(values, [True] * 24 + [False] * 2, [0] * 24 + [1] * 2)
    assert limits["transport"] == [-9, None]
    assert report["peak"][0]["rank"] == 2
    assert not u.decisions(0, values[0], limits)["transport"]
    assert u.decisions(0, values[1], limits)["transport"]
    assert u.decisions(1, values[0], limits)["transport"]
    assert all(u.decisions(0, values[10], limits).values())
    assert not u.decisions(1, values[0], limits)["zero_any"]


def test_abstain_delivers_no_answer():
    d = u.Decision(0, {}, {}, u.Verdict(object(), False, -9, 0))
    assert d.answer is None
    assert d.verdict.proposal is not None
