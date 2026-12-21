import numpy as np
import torch
from safetensors.torch import save_file
from equisymbol.visual_dialogue import gap_decision as g
from radial.stream_folio import Folio, Glyph


def test_long_and_short():
    for n in (1, 3, 7, 63, 64, 65, 80, 82, 94, 124, 200, 219, 3306):
        starts, w = g.ownership(n, 64)
        assert len(w) == n
        for k, p in enumerate(w):
            assert starts[p // 64] + p % 64 == k
            assert p // 64 == max(
                (j for j, a in enumerate(starts) if a <= k < a + 64),
                key=lambda j: min(k - starts[j], 63 + starts[j] - k),
            )


def test_channel_and_abstention():
    chars = ["", "a", "水", "冰", "永"]
    m = g.channel(
        chars,
        [{"水": ["冰", "冰", "水", "no"], "冰": ["永", "水"]}, {"水": ["冰"]}, {}],
    )
    np.testing.assert_allclose(m.sum(axis=0), [0, 0, 1, 1, 1])
    assert m[3, 2] == 0.75 and m[4, 2] == 0.25
    # Equal weights over two legal alternatives leave exactly 1:1 posterior
    # odds, so that no operation is preferred. Earliest then lowest address.
    zero = torch.zeros(4, 5, dtype=torch.double)
    zero[:, 2:4] = np.log(2)
    log_m = torch.tensor(g.channel(chars, [{}, {}, {}])).log()
    d = g.decide(zero, torch.tensor([4, 4, 4, 1]), log_m, [1, 2, 1])
    assert d[0].predicted == 2 and d[0].log_odds == 0 and not d[0].accepts
    assert d[1].site == 0 and not d[1].accepts and d[2] is None


def small():
    text = "水冰永A"
    a = np.stack([[g.forms(g.stamp(c, f)) for c in text] for f in (0, 1)])
    gal = g.Palette([0, *map(ord, text)], np.pad(a, ((0, 0), (1, 0), (0, 0), (0, 0))))
    return gal, g.Shape(width=32, heads=4, blocks=1, hidden=48, classes=5, steps=8)


def test_raw_cells_no_metadata():
    gal, _ = small()
    line = g.print_cells("冰水木", True)
    assert gal.line(line, True) == [2, 1, 0]
    ch = line.cells[1]
    bogus = Glyph(ch.width, ch.height, ch.rgba, text="错", suggested="坏")
    other = Folio(tuple([line.cells[0], bogus, line.cells[2]]))
    assert gal.line(other, True) == gal.line(line, True)
    change = g.Change(0, 1, -1)
    assert change.render(line, gal, True) == line
    altered = change.render(line, gal, True, True)
    assert altered.cells[0] == line.cells[1] and altered.cells[2] == line.cells[2]


def test_against_naive_manual(tmp_path):
    gal, shape = small()
    r = g.Context(gal, "cpu", shape)
    n = np.array([0, 4, 1, 9, 2])
    b = np.arange(25).reshape(5, 5)
    r.counts(n, b)
    r.errors([{}, {}, {}])
    one = tmp_path / "x.safetensors"
    net = g.GapReader(shape)
    save_file(net.state_dict(), one)
    r.add("meaning", one, np.arange(5))
    r.add("permutation", one, np.asarray([0, 3, 1, 4, 2]))
    seq = [[1, 2, 3, 4], [3, 1, 3, 2, 3, 3, 4, 3, 2, 1, 3, 0]]
    faces = [0, 1]
    score = r.unexpected(seq, faces)
    rows, styles, select = map(r.tensor, g.lay_out(seq, faces, 8, 5))
    for k in range(4):
        p = (n + 1) / (n + 1).sum()
        t = (b + 32 * p) / (32 + b.sum(1, keepdims=True))
        vals = (p if not k else t[seq[0][k - 1]]) * (
            1 if k == 3 else t[:, seq[0][k + 1]]
        )
        cost = -np.log(vals[seq[0][k]] / vals.sum())
        np.testing.assert_allclose(score["markov"][0][k], cost)
    y = net(
        torch.tensor(gal.images[0, np.array(seq[0])])
        .unsqueeze(0)
        .new_zeros((1, 8, 20, 20)),
        torch.zeros((1, 8), dtype=torch.bool),
    )
    assert y.shape == (1, 8, 5)
    printed = torch.tensor(gal.images[0, rows[0].clamp_max(4)])[None]
    match = net(printed, (rows == 5)[:1])[0, :4]
    torch.testing.assert_close(
        match, r.logits("meaning", rows, styles, select)[:4], atol=3e-6, rtol=1e-5
    )
    changes = r.query(seq, faces)
    assert set(changes) == set(g.ARMS)
    for tag, decisions in changes.items():
        assert len(decisions) == 2
        logits = r.logits(tag, rows, styles, select).detach().numpy()
        base = 0
        for chosen, line in zip(decisions, seq):
            choices = [
                (
                    float(logits[base + i, j])
                    - float(logits[base + i, h])
                    + float(r.log_channel[h, j])
                    - np.log(len(line)),
                    -i,
                    -j,
                )
                for i, h in enumerate(line)
                for j in (1, 2, 3)
                if j != h and h in (1, 2, 3)
            ]
            opt = max(choices)
            assert (chosen.site, chosen.predicted) == (-opt[1], -opt[2])
            np.testing.assert_allclose(chosen.log_odds, opt[0], atol=1e-6)
            base += len(line)
