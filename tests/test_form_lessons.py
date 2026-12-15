import numpy as np
import torch
from research import fit_form_selector as ff
from research import prepare_form_selector as pp
from radial.form_ink import print_cell, TITLES
from radial.form_order import orient, PLANS


def test_schedule():
    sizes = np.arange(1, ff.POOL * 2 + 1) % 300 + 1
    a, b, w = ff.grid(sizes, 0)
    x, y, check = ff.grid(sizes, 0)
    assert np.array_equal(x, a) and np.array_equal(y, b) and w == check
    assert (sizes[a] <= np.array(w)[:, None]).all()
    assert len(set(b.ravel())) == 7
    assert ff.lr(ff.STEPS) == ff.RATE * 0.05
    assert ff.lr(800) == ff.RATE


def test_picture_only_teaching(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    for mod in (pp, ff):
        monkeypatch.setattr(mod, "N", ff.POOL)
    monkeypatch.setattr(pp, "DEV", 64)
    monkeypatch.setattr(pp, "DATA", tmp_path / "cells.npz")
    monkeypatch.setattr(pp.corpus, "prior", lambda c: False)
    old = [("甲", "问§字", [1, 4], [1, 4], "archive_pair", 1)]
    r = pp.encode_data(old, list("金甲龍"), list("水山"), set(), set(), set(), set())
    assert r["subjects"] == 3
    ds = ff.Lectures("cpu", pp.DATA)
    x, y = ds.fetch(torch.arange(2), None, 64)
    assert x[0].size() == (2, 64, 256)
    o = orient([print_cell(c) for c in TITLES])
    assert tuple(o[a] for a in PLANS[int(y[2][0])]) == (1, 4)
    assert y[0][0] == 1 and y[1][0, 2] == 6
    assert torch.equal(x[0][0, 1], x[2][o.index(0)])
    model = ff.net.Selector()
    for joint in (False, True):
        b, aug, widths = ds.epoch(0)
        u, v = ds.fetch(b[2, :4], aug[2, :4], widths[2])
        p, s = model(*u)
        assert torch.all(torch.isfinite(s))
        h, k = ff.net.loss(p, s, *v, ds.plan, joint)
        assert h + k > 0
        assert torch.isfinite(h + k)
    score = ff.evaluate(model, ds, True)
    assert score["head_loss"] > 0


def test_redraw():
    p = [dict(question="A 水?", at=2, split="switch")]
    mask = pp.withheld(p)
    assert pp.scrub("a §.") in mask and "§" not in mask
    assert pp.scrub("Show all the surviving forms you have for §.") in mask
