"""Teacher geometry and interval objective checks on synthetic printed entries."""

from types import SimpleNamespace
import torch
import numpy as np
from equisymbol.visual_dialogue import visual_subject as v, volume
from research.visual_quotation import fit, panel, prepare
from radial.stream_folio import Glyph


def test_likelihood_and_gradients():
    torch.manual_seed(90)
    model = v.Locator()
    pages = [
        prepare.painted("A few notes about the " + t + " form.", 22, len(t), False, j)
        for j, t in enumerate(["root", "tree", "日"])
    ]
    pix = torch.tensor(np.stack([p[0] for p in pages]))
    y = torch.zeros((len(pages), v.LIMIT, 3))
    for i, (_, g, _, _) in enumerate(pages):
        y[i, : len(g)] = torch.as_tensor(g)
    span = torch.tensor([p[2] for p in pages])
    indices = y[..., 1].div(v.SIZE_Y).long() * v.COLS + y[..., 0].div(v.SIZE_X).long()
    mask = torch.arange(v.LIMIT) < span[:, 2, None]
    m = model.eval()
    _, _, _, a, b, h = m(pix, indices, mask)
    brute = []
    for i, (begin, end, n) in enumerate(span.tolist()):
        entries = [
            a[i, x] + b[i, j] + h[i, x : j + 1].sum()
            for x in range(n)
            for j in range(x, n)
        ]
        brute.append(
            torch.stack(entries).logsumexp(0)
            - a[i, begin]
            - b[i, end]
            - h[i, begin : end + 1].sum()
        )
    loss, details = fit.terms(m, pix, y, span)
    torch.testing.assert_close(details[3], torch.stack(brute).mean())
    model.train()
    loss, details = fit.terms(m, pix, y, span)
    assert loss > 0 and details.isfinite().all()
    loss.backward()
    assert all(
        z.grad is not None and z.grad.isfinite().all() for z in model.parameters()
    )


def test_schedule_no_exclusions():
    plan = fit.schedule()
    assert plan.shape == (15360, 64)
    assert np.array_equal(plan, fit.schedule())
    np.testing.assert_array_equal(
        np.sort(plan.reshape(20, -1), axis=1), np.tile(np.arange(49152), (20, 1))
    )
    assert (
        abs(fit.rate(768) - 0.002) < 1e-8 and abs(fit.rate(15360) - 0.002 * 0.03) < 1e-8
    )


def test_two_original_addresses():
    marks = []
    for k, u in [("oracle", "sun"), ("bronze", "day")]:
        g = Glyph.from_image(volume.strip(u))
        marks.append(
            volume.Slot(k, volume.STAGES[k], g, ({"field": k, "source": "fixture"},))
        )
    t = volume.Table("日", tuple(marks))
    row, ref = panel.candidate(
        SimpleNamespace(head="日", group="fixture"), t, "sign", "sign", 1, "rank"
    )
    assert "answers" not in row and row["questions"][0]["language"] == "zh"
    assert (
        ref["answers"][1]["field"] == "bronze"
        and ref["answers"][0]["ink"] == marks[0].ink.digest
    )
    assert len(panel.summary([row])[0]["labels"]) == 2
    assert not (set(panel.SHOW) | set(panel.QUOTE)) & set(prepare.VOICE)
