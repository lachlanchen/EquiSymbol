"""Question erasure, full scoring and bootstrap fixtures without evaluation material."""

from __future__ import annotations
import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from radial.stream_glance import Selector
from radial.stream_folio import Folio, Glyph
from radial.stream_glance_reader import Reader
from research import emit_stream_parallel as run, grade_stream_parallel as grade


def test_question_weighted_article_draws():
    y = np.array([[1, 1], [0, 1], [1, 0], [1, 1]], dtype=np.int8)
    draws, count, n = grade.samples(y, ["a", "b", "b", "b"], 80)
    rng = np.random.default_rng(grade.SEED)
    choices = rng.integers(2, size=(80, 2))
    repeated = [np.vstack([y[:1] if a == 0 else y[1:] for a in pair]).mean(0) for pair in choices]
    np.testing.assert_array_equal(draws, repeated)
    np.testing.assert_array_equal(n, [1, 3])
    np.testing.assert_array_equal(count, [[1, 1], [2, 2]])


def test_blanking_keeps_order_and_erases_every_match_on_one_row():
    torch.set_num_threads(1)
    one, two = Glyph(2, 1, b"\0\0\0\xff" * 2), Glyph(2, 1, b"\xff\xff\xff\xff" * 2)
    q = Folio((one, two, one))
    p = Folio((one, two, one, two))
    reader = Reader(Selector("shift").eval().requires_grad_(False), compiled=False)
    raw = reader.observe([(q, p), (q, p)])
    y = run.erase(raw, [dict(view="original"), dict(view="erased")])
    assert raw.page.layout[1, :, 8:].any()
    assert not y.page.layout[1, :, 8:].any() and not y.page.source[1, :3].any()
    assert torch.equal(y.page.layout[0], raw.page.layout[0])
    assert torch.equal(y.page.layout[:, :, :8], raw.page.layout[:, :, :8])
    assert torch.equal(y.page.source[:, 3:], raw.page.source[:, 3:])
    assert torch.equal(y.page.sizes, raw.page.sizes)
    assert torch.equal(y.bank, raw.bank)
    assert run.base.whole.blank_question(raw.page).layout[0].equal(y.page.layout[1])


def test_full_source_bytes_and_logit_check():
    torch.set_num_threads(1)
    torch.manual_seed(99)
    q = Folio((Glyph(1, 1, b"\xff\xff\xff\xff"),) * 4)
    p = Folio((Glyph(1, 1, b"\0\0\0\xff"),) * 6)
    reader = Reader(Selector("shift").eval().requires_grad_(False), compiled=False)
    pairs = [(q, p)]
    view = reader.observe(pairs)
    archive = BytesIO()
    ledger = BytesIO()
    value = dict(sizes=[4, 6], scores={})

    def give(_, scores):
        run.base.previous.store_logits("shift", ledger, [value], scores)

    out = reader.choose(pairs, view, record=give)[0]
    with ZipFile(archive, "w") as z:
        r = run.base.emit_row(out, "shift", p, z, set())
    with ZipFile(archive, "r") as z:
        ledger.seek(0)
        assert grade.prior.check(z, p, r, {"shift": ledger}, value)[0] == 21
        ledger.seek(0)
        with pytest.raises(AssertionError):
            grade.prior.check(z, p, r | dict(left=999), {"shift": ledger}, value)
        assert hashlib.sha256(ledger.getvalue()).hexdigest() == value["scores"]["shift"]


def row(i, view, moved):
    statuses = {
        k: dict(same=not moved, certified=not moved, gap=0.2, hellinger_squared=0.01) for k in run.ARMS
    }
    flags = {
        k: dict(left=int(moved), right=int(moved) + 1, exact=(i % 2 == int(moved))) for k in run.ARMS
    }
    return dict(
        uid=i,
        article=str(i // 2),
        view=view,
        arms=flags,
        q_pixels="q",
        p_pixels=view,
        sizes=[1, 8],
        stability=statuses,
    )


def test_certificate_counts_wrong_answers_separately():
    rows = [row(i, "original", False) for i in range(4)]
    other = [row(i, "forms", i > 1) for i in range(4)]
    result = grade.controls(rows, other[::-1], "forms")
    summary = result["stability"]["together"]
    assert summary["same"] == 2 and summary["certified"] == 2
    assert summary["same_wrong"] == summary["certified_wrong"] == 1
    assert result["both"]["arms"]["together"]["hits"] == 1
    assert result["both"]["contrasts"]["together-more"]["interval"] == [0.0, 0.0]
    other[1]["arms"]["together"]["right"] = 10
    with pytest.raises(AssertionError):
        grade.controls(rows, other, "forms")
