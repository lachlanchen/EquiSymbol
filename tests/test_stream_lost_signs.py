from dataclasses import replace
from itertools import combinations, product
import math

import pytest

from radial.stream_folio import Folio, Glyph
from radial.stream_lost_signs import Proposal, read, send, threshold
from research.allocate_missing_strokes import rank_failure


def pict(*values):
    return Folio(
        tuple(
            Glyph(1, 1, bytes([num, 255 - num, 61, 41]), text=chr(65 + j))
            for j, num in enumerate(values)
        )
    )


def test_tie_is_retained_and_original_pixels_cross():
    b = pict(1, 8, 33)
    q = pict(252, 73, 128, 250)
    near = (
        Proposal(2, 0.875, 0.1),
        Proposal(1, 0.90, 0),
        Proposal(1, 0.95, 0.02),
        Proposal(2, 0.7, 0.05),
    )
    reply = send(b, q, near, "cosine", 0.875)
    assert reply.ids == (len(b), len(b), 1, len(b))
    assert reply.answer == pict(252, 73, 8, 250).strip_labels()
    assert Folio.join(list(reply.answer.pages())) == reply.answer
    assert send(b, q, near, "forced").ids == (2, 1, 1, 2)
    assert read(b.strip_labels(), q.strip_labels(), reply.wire)[0] == reply.answer
    assert all(x.text is None for x in reply.answer.cells)


def test_carrier_repairs_and_binds_both_inputs():
    b = pict(1, 2, 3)
    q = pict(27, 13)
    p = (Proposal(1, 1, 0.25), Proposal(0, 0.5, 0.1))
    x = send(b, q, p, "ratio", 0.5)
    raw = x.wire.packet
    changed = replace(x.wire, packet=bytes([raw[0] ^ 4]) + raw[1:])
    img, d = read(b, q, changed)
    assert d.errors[0] == (1, 0) and img == x.answer
    for a, c, w in [
        (b, q, replace(x.wire, canonical="0" * 64)),
        (b.take([1, 0, 2]), q, x.wire),
        (b, q.take([1, 0]), x.wire),
        (b, q, replace(x.wire, packet=raw[:-1])),
    ]:
        with pytest.raises(ValueError):
            read(a, c, w)


def test_distance_score_is_bounded_and_ties_do_not_authorize_replacement():
    for v in [
        Proposal(1, 1.000001, 0.01),
        Proposal(1, 1, 0.2),
        Proposal(0, 0.8, 0.05),
        Proposal(1, 1.0, 0),
    ]:
        val = v.confidence("ratio")
        assert math.isfinite(val) and 0 <= val <= 1
        assert v.action(2, "ratio", val) == 2
    for i, s, g in [(-1, 1.0, 0.2), (0, float("nan"), 0), (1, 1, -0.1), (0, 0, 1.3)]:
        with pytest.raises(ValueError):
            Proposal(i, s, g)
    v = Proposal(1, 0.9, 0.05)
    with pytest.raises(ValueError):
        v.action(2, "cosine", float("nan"))
    with pytest.raises(ValueError):
        v.action(2, "bad", 0.8)
    with pytest.raises(ValueError):
        v.action(2, "forced", 0.8)
    with pytest.raises(ValueError):
        threshold([(v,)], "ratio", 0)
    with pytest.raises(ValueError):
        send(pict(77, 33), pict(2, 3), (v,), "cosine", 0.5)
    with pytest.raises(ValueError):
        send(pict(2), pict(2), (v,), "forced")


@pytest.mark.parametrize("rule", ["cosine", "ratio"])
def test_count_bound_on_exhaustive_paired_prints_with_ties(rule):
    # A sharper cutoff on just the first view can miss substitutions on the second.
    all_ids = range(7)
    views = [
        (Proposal(0, 0.3 + i * 0.1, 0.1), Proposal(1, 0.2 + (i % 3) * 0.2, (i % 2) * 0.15))
        for i in all_ids
    ]
    for n in (2, 3, 5):
        choices = list(combinations(all_ids, n))
        for m, k in product(range(1, len(all_ids) - n + 1), range(1, n + 1)):
            bad = 0
            for c in choices:
                t = threshold((views[i] for i in c), rule, k)
                false = sum(
                    any(v.action(2, rule, t) != 2 for v in views[i]) for i in all_ids if i not in c
                )
                bad += int(false >= m)
            assert bad <= rank_failure(n, len(all_ids) - n, m, k) * len(choices)
