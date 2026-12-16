"""The visual target must be predictable without leaking the supervised address."""

from dataclasses import replace
import math

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from equisymbol.answer_prediction import AnswerPredictor, MODES, Reader, parts, pictures
from radial.stream_folio import Folio, Glyph
from radial.stream_image_pointer import Page, INTERVAL
from research.answer_prediction import learning as learn
from research.stream_legend import sha


def fresh():
    torch.manual_seed(8127000)
    return AnswerPredictor()


def batch(paired=False):
    rng = torch.Generator().manual_seed(78)
    idx = torch.randint(1, 16, (2, 40), generator=rng)
    page = Page(
        idx,
        torch.randint(0, 256, (2, 40, 18), generator=rng, dtype=torch.uint8),
        None,
        torch.tensor([[5, 33], [5, 33] if paired else [8, 25]], dtype=torch.int32),
    )
    bank = torch.rand((16, 256), generator=rng)
    labels = torch.tensor([[9 * INTERVAL + 1, 9 * INTERVAL + 2, -1]] * 2)
    return page, bank, labels, paired


def test_passage_keys_ignore_question_length_layout_and_padding():
    model = fresh().eval()
    assert model.size() == 386084 < 405662
    page, bank, _, _ = batch()
    x = page.source.clone()
    x[1, 8:33] = x[0, 5:30]
    page = page._replace(source=x, sizes=torch.tensor([[5, 25], [8, 25]]))
    with torch.no_grad():
        field, keys = model.local(pictures(page, bank), *parts(page))
        changed = page._replace(source=x.clone(), layout=page.layout.clone())
        changed.source[1, 33:] = 3
        changed.layout[1, 33:] = 139
        torch.testing.assert_close(model(page, bank), model(changed, bank))
        for f in field, keys:
            torch.testing.assert_close(f[0, 5:30], f[1, 8:33], rtol=0, atol=0)
    # A perturbation at the passage edge reaches its own neighbours only.
    p = page._replace(source=x.clone())
    p.source[0, 5] = 0
    out, _ = model.local(pictures(p, bank), *parts(p))
    assert (out[0, 5:8] != field[0, 5:8]).any()
    assert torch.equal(out[0, :5], field[0, :5])


def test_answer_supervision_is_a_set_and_cost_is_correct():
    page, _, labels, _ = batch()
    targets = learn.endpoints(page, labels)
    assert targets.sum().item() == 6
    assert targets[0, 0].nonzero().flatten().tolist() == [9]
    assert targets[0, 1].nonzero().flatten().tolist() == [10, 11]
    shifted = learn.endpoints(page, labels, True)
    assert shifted[0, 1].nonzero().flatten().tolist() == [26, 27]
    assert shifted[1, 1].nonzero().flatten().tolist() == [22, 23]
    vals, _ = learn.predict_loss(torch.zeros(2, 2, 32), torch.zeros(2, 40, 2, 32), page, labels, False)
    assert vals.item() == pytest.approx(sum(math.log(n) + math.log(n / 2) for n in [33, 25]) / 4)
    p = page._replace(sizes=torch.tensor([[5, 7], [8, 4]]))
    assert learn.endpoints(p, labels, True)[0, 1].nonzero().flatten().tolist() == [6, 7]


def test_question_and_mask_independent_of_truth():
    page, bank, labels, _ = batch()
    query, live = parts(page)
    hidden = 0
    for i in range(32):
        a, mask = learn.mask(page, i)
        assert torch.equal(a.source, learn.mask(page, i)[0].source)
        assert not (mask & (query | ~live)).any()
        assert torch.equal(a.source[~mask], page.source[~mask])
        assert not a.source[mask].any()
        assert torch.equal(a.layout[..., :8], page.layout[..., :8])
        assert not a.layout[mask.any(1), :, 8:].any()
        hidden += int(mask.sum())
    assert 0 < hidden < 32 * 58
    model = fresh().eval()
    y, d = model.fields(page, bank)
    assert d.shape == (2, 2, 32) and torch.allclose(d.norm(dim=-1), torch.ones(2, 2))
    for i in range(2):
        n = int(page.sizes[i, 1])
        assert int(y[i].isfinite().sum()) == n * (n + 1) // 2
    loss = torch.nn.functional.cross_entropy(y, labels[:, 0])
    grad = torch.autograd.grad(loss, (model.local.keys.weight, model.directions))
    assert all(g.abs().sum() > 0 for g in grad)


def test_clean_target_opposite_face_frozen_and_controlled():
    net = learn.Learner(fresh())
    page, bank, labels, paired = batch(True)
    a = net.intact(page, bank, False)
    b = net.intact(page, bank, True)
    assert not b.requires_grad and torch.equal(a.flip(0), b) and not torch.equal(a, b)
    grads = []
    supervised = []
    for arm in MODES:
        torch.manual_seed(131)
        loss, record = net((page, bank, labels, paired), arm, 15)
        loss.backward()
        supervised.append(float(record[0]))
        grads.append(net.model.directions.grad.clone())
        assert all(p.grad is None for p in net.teacher.parameters())
        net.zero_grad(set_to_none=True)
    assert max(supervised) == min(supervised)
    assert all(not torch.equal(x, y) for i, x in enumerate(grads) for y in grads[:i])
    p = net.teacher.eye[0].weight.clone()
    with torch.no_grad():
        net.model.local.eye[0].weight.add_(0.1)
    net.update_average()
    torch.testing.assert_close(net.teacher.eye[0].weight, p + 0.1 * (1 - learn.DECAY))


def test_unknown_ink_passthrough_and_weight_pin(tmp_path):
    weights = tmp_path / "reader.safetensors"
    save_file(fresh().state_dict(), str(weights))
    with pytest.raises(ValueError):
        Reader.load(weights, checksum="1" * 64, arm="predict")
    m = Reader.load(weights, checksum=sha(weights), arm="predict", compiled=False)
    r = np.random.default_rng(4001)
    ink = [Glyph(20, 24, r.bytes(20 * 24 * 4)) for _ in range(33)]
    q, p = Folio(tuple(ink[:5])), Folio(tuple(ink[5:]))
    output = m.select(q, p)
    assert output.pictures == p.take(range(output.start, output.stop))
    renamed = Folio(tuple(replace(x, text="水", suggested="日", confidence=0.9) for x in p.cells))
    assert m.select(q, renamed, m.page(p)) == output
