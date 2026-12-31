"""Small optical fixtures for the actual training and delivery code. No examples or weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from equisymbol import quote_fit as fit
from equisymbol import quote_lessons as learn
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.window_reader import windows


def sample(n, q=10, long=False):
    views = windows(n, q)
    own = learn.ownership(views, q)
    steps = max(v.size for v in views) + q
    a = len(views)
    # A complete sequence with several glyphs in one visual run.
    idx = np.arange(steps, dtype="i4") // 7 + 1
    words = np.full((a, int(idx.max()) + 2), 5, dtype="i4")
    mark = np.tile(idx, (a, 1))
    sizes = np.array([(q, v.size) for v in views], dtype="i4")
    ids = np.zeros_like(mark)
    layout = np.ones((a, steps, 18), dtype="f4")
    for j, (h, v) in enumerate(sizes):
        mark[j, h + v :] = 0
        words[j, idx[h + v - 1] + 1 :] = 1
    labels = np.array([[2, 5], [0, n]] if long else [[2, 5]], dtype="i4")
    return learn.Example(words, mark, ids, layout, sizes, own, labels)


def test_pack_and_address(tmp_path):
    tab = learn.Palette()
    x = torch.randn((4, 12, 384))
    x[:, 1] = x[:, 0]
    i = tab.intern(x)
    assert (i[:, 0] == i[:, 1]).all()
    np.testing.assert_array_equal(tab.array()[i], x.numpy())
    group = [sample(8), sample(1200, long=True), sample(4096)]
    file = tmp_path / "data"
    pin = learn.save(file, group, tab)
    with pytest.raises(ValueError):
        learn.load(file, "c" * 64)
    samples, palette = learn.load(file, pin)
    field, locs, n, labels = learn.batch(samples, torch.from_numpy(palette))
    assert n.tolist() == [8, 1200, 4096] and labels.shape == (3, 2, 2)
    width = field.marks.shape[1]
    start = 0
    for j, s in enumerate(samples):
        views = windows(len(s.own), 10)
        for pos, pair in enumerate(s.own):
            k, offset = map(int, pair)
            v = views[k]
            assert v.first <= pos < v.stop and offset == 10 + pos - v.origin
            assert locs[j, pos] == (start + k) * width + offset
        start += len(views)


def test_folder_and_targets(tmp_path):
    outside = tmp_path / "parent.txt"
    outside.write_text("page")
    child = tmp_path / "lessons"
    child.mkdir()
    (child / "linked.txt").symlink_to(outside)
    for path in [str(outside), "../parent.txt", "linked.txt"]:
        with pytest.raises(ValueError):
            learn.item(child, dict(file=path))
    view = SimpleNamespace(original=[2, 3, 4])
    for bad in (
        [],
        [dict(start=False, stop=1)],
        [dict(start=1, stop=4)],
        [dict(start=1, stop=1)],
    ):
        with pytest.raises(ValueError):
            learn.labels(view, bad)
    assert learn.labels(view, [dict(start=1, stop=2)] * 2) == [(1, 2)]


def test_variable_size_schedule():
    rows = [sample(x) for x in (5, 20, 89, 950, 1130, 1700, 3890)] * 6
    plan, receipt = fit.steps(rows, 31, 3)
    assert (plan, receipt) == fit.steps(rows, 31, 3)
    assert len(plan) % 3 == 0
    for ids in plan:
        assert len(ids) <= 16 and sum(rows[j].shape[0] for j in ids) <= 32


def test_fitting_both_sides_of_boundary(tmp_path):
    torch.manual_seed(13)
    trunk = EvidenceReader(256, depth=12)
    parent = SimpleNamespace(model=SimpleNamespace(base=trunk))
    original = fit.signature(trunk)
    bundle = ([sample(13), sample(151, long=True)], np.full((1, 384), 0.24, dtype="f4"))
    target = tmp_path / "reader"
    result, pin = fit.fit(parent, bundle, target, device="cpu", seed=5, passes=2)
    assert result["setup"]["trainable"] < 1_000_000 and result["steps"] == 2
    assert fit.signature(trunk) == original
    net = fit.restore(parent, target, pin)
    f, loc, n, _ = learn.batch(bundle[0], torch.from_numpy(bundle[1]))
    with torch.no_grad():
        ans = net(f, loc, n)
        assert torch.isfinite(ans.log_total()).all()
    with pytest.raises(ValueError):
        fit.restore(parent, target, "b" * 64)
    with pytest.raises(FileExistsError):
        fit.fit(parent, bundle, target)


def test_selection_hash_omissions():
    from research.notice_lessons.selection import reserve_question, split

    train = [
        dict(title="first", question=f"What is {j}?", page=f"paragraph {j} text")
        for j in range(90)
    ]
    dev = [
        dict(
            title="second",
            question=r["question"],
            page="Paragraph-0 text.",
            spans=[[0, 97]],
        )
        for r in train
    ]
    x, seen, counts = split(train, dev)
    assert 0 < len(x) < 89 and len(seen) == len(x)
    assert not any(reserve_question(k["question"]) for k in x)
    assert all(k["page"] != train[0]["page"] for k in x)
    assert counts["long"] == 90 and counts["held_counts"]["passage_overlap"] == 1
    with pytest.raises(AssertionError):
        split(train, [dict(dev[0], title="first")])
