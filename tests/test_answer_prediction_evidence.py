from __future__ import annotations


import numpy as np
import torch
import pytest

from equisymbol.answer_prediction import AnswerPredictor
from research.answer_prediction import emit, verify, grade, time
from radial.stream_image_pointer import Page


def test_omit_only_affects_direct_score_and_restores():
    torch.manual_seed(36)
    reader = AnswerPredictor().eval()
    bank = torch.rand(10, 256)
    page = Page(
        torch.randint(1, 10, (1, 33)),
        torch.randint(0, 256, (1, 33, 18), dtype=torch.uint8),
        None,
        torch.tensor([[5, 28]]),
    )
    logits, p = reader.fields(page, bank)
    with emit.omit(reader):
        bare, p2 = reader.fields(page, bank)
    torch.testing.assert_close(p, p2, rtol=0, atol=0)
    torch.testing.assert_close(reader(page, bank), logits, rtol=0, atol=0)

    def view(x):
        return x[0, 5 * 96 :].reshape(28, 96).detach().numpy()

    _, size = verify.contribution(view(logits), view(bare))
    assert 0 < size <= 8


def test_upper_bound_uses_both_endpoints():
    y = np.full((8, 96), -np.inf, dtype=np.float32)
    y[5, :3] = [0, -9, -9]
    y[2, 2] = -17
    _, bound = verify.contribution(y, y)
    assert bound == 0 and verify.contribution(y, y)[0]["certified"] == 1
    # Only one end differs. An adversarial score shift changing it by 10 must fail.
    d = y.copy()
    d[5, 0] -= 5
    d[5, 1] += 5
    with pytest.raises(AssertionError):
        verify.contribution(d, y)
    y[2, 2] = -14
    d = y.copy()
    d[5, 0] -= 8
    d[2, 2] += 8
    x, _ = verify.contribution(d, y)
    assert x["changed"] == 1 and not x["certified"] and not x["one_end"]


def test_resampling_keeps_articles_and_counts_questions():
    a = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.int8)
    _, rep = grade.compare(a, ["a", "b"], ["first", "first", "second"], 0, 128)
    assert set(rep["a"]) == {0, 2 / 3, 1}
    assert np.allclose(rep["a"] + rep["b"], 1)


def test_timer_no_speed_claim_from_parameter_ratio():
    rows = [
        dict(model=k, pass_index=j, ns=100 if k == "pages" else 30, parity=True)
        for k in time.ARMS
        for j in range(3)
        for i in range(48)
    ]
    x = time.summary(rows)
    assert x["pages"]["speed_vs_pages"] == 1
    assert x["predict"]["speed_vs_pages"] == pytest.approx(100 / 30)


def test_raster_erasure_and_token_erasure_have_different_identity():
    def group(section, view, q):
        return [
            dict(
                section=section,
                view=view,
                uid=0,
                article="0",
                slot=0,
                q_pixels=q,
                p_pixels="a",
                sizes=[4, 10],
                arms={name: dict(exact=True) for name in grade.NAMES},
            )
        ]

    for section in ["extra", "development"]:
        args = group(section, "same", "q")
        blank = group(section, "erased", "q" if section == "extra" else "white")
        assert grade.panel(args, blank, 0, False, 12)[0]["erasure"]["predict"]["delta"] == 0
        blank[0]["p_pixels"] = "other"
        with pytest.raises(AssertionError):
            grade.panel(args, blank, 0, False, 12)
