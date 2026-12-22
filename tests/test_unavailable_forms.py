"""Tests require neither learned weights nor the public illustration inventory."""

from itertools import product
from types import SimpleNamespace
from math import log
import numpy as np
import pytest
import torch
from PIL import Image
from equisymbol.visual_dialogue import (
    glance,
    ink,
    volume,
    visual_quotation as quote,
    unavailable_forms as test,
)
from radial.stream_folio import Glyph
from research.unavailable_forms import result, recount


def test_three_absent():
    d = test.compare([log(0.4)], [log(0.2)] * 3)
    assert d.strongest and not d.pooled and d.chance_absent == pytest.approx(0.6)
    assert not test.compare([0.5], [0.5]).strongest
    assert not test.compare([log(2)], [0, 0]).pooled
    assert test.compare([-800.0], [-1801.0, -1750.0]).pooled
    assert not test.compare([-1200], [1200]).pooled
    assert test.compare([3, 4], []).chance_absent == 0
    for visible, gone in [([float("nan")], []), ([], [0]), ([1], [float("inf")])]:
        with pytest.raises(ValueError):
            test.compare(visible, gone)


def test_exact_bound():
    for k in range(1, 6):
        exact = (k - 1) / (k + 1)
        for counts in product(range(1, 5), repeat=k + 1):
            p = np.double(counts) / sum(counts)
            h = test.compare([log(p[0])], list(map(log, p[1:])))
            best = max(p[0], p[1:].sum())
            paid = p[0] if h.strongest else p[1:].sum()
            assert not h.pooled or h.strongest
            assert (p[0] if h.pooled else p[1:].sum()) == pytest.approx(best)
            assert best - paid <= exact + 1e-12
        d = 1e-8
        u = (1 - d) / (k + 1)
        x = u + d
        assert k * u - x >= exact - 1e-7


def test_labels_read_only():
    m = glance.Glance().eval()
    inv = test.reference()
    assert len(set(inv.keys)) == 6
    torch.set_num_threads(1)
    signs = tuple(volume.STAGES.keys())
    q = ink.snapshot("Which mark is earlier?")

    def decision(rows):
        page = quote.Sheet.print(volume.Table("book", rows))
        ans = SimpleNamespace(
            reply=page.channel[0], sheet=page, decision=quote.address([1.0] * len(rows))
        )
        return inv.inspect(m, q, ans)

    rows = tuple(
        volume.Slot(
            k,
            volume.STAGES[k],
            Glyph.from_image(Image.new("RGB", (128, 128), (i, i, i))),
            (),
        )
        for i, k in enumerate(signs)
    )
    a = decision(rows)
    assert (
        a.visible == inv.keys
        and not a.outside
        and all(a.returnable(k) for k in test.POLICIES)
    )
    b = decision(rows[::2])
    assert len(b.outside) == len(b.logits) == 3
    changed = tuple(
        volume.Slot(row.field, row.label, rows[i + 1].ink, ())
        for i, row in enumerate(rows[::2])
    )
    assert decision(changed) == b
    unknown = decision((volume.Slot("other", "Later", rows[0].ink, ()),))
    assert unknown.reason == "unknown_caption" and not unknown.returnable("strongest")


def test_bootstrap_replay():
    n = 64
    rng = np.random.default_rng(34)
    cases = []
    cells = []
    for h in range(n):
        for j in range(6):
            present = j <= h % 4
            opened = bool(rng.random() > 0.1)
            picked = bool(rng.random() > 0.2)
            keep = [True, False, h % 2 == 1, h % 4 == 1]
            hit = [opened and (k and picked if present else not k) for k in keep]
            chance = float(rng.random())
            cases.append(
                dict(
                    entry=h,
                    slot=j,
                    available=present,
                    opened=opened,
                    forecast=chance,
                    sent=dict(zip(result.ARMS, keep)),
                    correct=dict(zip(result.ARMS, hit)),
                    decisions=dict(
                        zip(result.ARMS, ("quoted" if k else "declined" for k in keep))
                    ),
                )
            )
            cells.append((h, j, int(present), opened, keep, hit, chance))
    first = result.counts(cases)
    first.update(result.contrast(cases, result.draws(n), first))
    assert recount.summarize(cells, first) == 7
    first["arms"]["raw"]["single"] += 1
    with pytest.raises(AssertionError):
        recount.summarize(cells, first)
