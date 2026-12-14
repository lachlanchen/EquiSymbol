import pytest
import torch
import numpy as np
from radial.stream_attention_transfer import ARMS, COLUMNS, Selector, positions, visual, Page
from radial.stream_image_pointer import Pointer
from radial.stream_pointer_vision import INDEX, local
from research.stream_attention_transfer import teacher, discrepancy, Teaching, COUNT
from research.train_stream_attention_transfer import verify_batch, parameters, update


def make():
    index = np.array([1, 4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 3, 3, 4, 1], np.int32)
    n = 6
    names = np.zeros(len(index), INDEX)
    names["confidence"] = 0.6
    x = local(index, names, "abcdef没编码的一段标记yz", n)
    assert len(index) == len(x)
    assert np.array_equal(x[:, COLUMNS], positions(index, n))
    p = Page(
        torch.tensor(index.astype("i8"))[None, :],
        torch.from_numpy(x[None]),
        None,
        torch.tensor([[n, len(index) - n]]),
    )
    return p, torch.randn(5, 384)


def test_retained_columns_have_no_reading():
    page, bank = make()
    verify_batch(page)
    student = Selector("alone").eval()
    assert not hasattr(student, "mass")
    assert student.dimensions()["stored"] == 981026 - (448 + 30) * 128
    y = student(visual(page), bank)
    other = page.layout.clone()
    other[:, :, [i for i in range(48) if i not in COLUMNS]] = 173
    ev = torch.randn(*page.source.shape, 448)
    assert torch.equal(y, student(visual(Page(page.source, other, ev, page.sizes)), bank))
    with pytest.raises(ValueError):
        student(page, bank)
    with pytest.raises(ValueError):
        student(visual(page)._replace(attention=ev), bank)
    torch.manual_seed(7)
    previous = Pointer("image").eval()
    torch.manual_seed(7)
    new = Selector("alone").eval()
    keep = torch.zeros_like(page.layout)
    keep[:, :, COLUMNS] = visual(page).layout
    assert torch.equal(new.form.weight, previous.form.weight[:, COLUMNS])
    torch.testing.assert_close(
        new(visual(page), bank), previous(page._replace(layout=keep), bank), rtol=1e-5, atol=1e-5
    )


def test_teacher_and_shift():
    raw = torch.randint(256, (4, 13, 17), dtype=torch.uint8)
    sizes = torch.tensor([[2, 1], [3, 7], [5, 8], [1, 11]])
    m, a = teacher(raw, sizes)
    _, b = teacher(raw, sizes, True)
    assert not a[~m].any() and not b[~m].any()
    for i, (q, p) in enumerate(sizes.tolist()):
        focus = raw[i, q : q + p].double()
        direct = 2 ** (-focus / 6)
        t = direct / direct.sum(0)
        torch.testing.assert_close(a[i, q : q + p].double(), t, rtol=3e-6, atol=1e-7)
        torch.testing.assert_close(b[i, q : q + p].double(), t.roll(p // 2, 0), rtol=3e-6, atol=1e-7)
    logits = torch.randn(a.shape, requires_grad=True)
    kl = discrepancy(logits, m, a)
    assert (kl >= 0).all() and kl[0] == 0
    kl.sum().backward()
    prob = logits.detach().masked_fill(~m[..., None], -torch.inf).softmax(1)
    torch.testing.assert_close(logits.grad, (prob - a) / 17, rtol=1e-5, atol=1e-7)


def test_update_all_conditions():
    ids = []
    scores = []
    page, bank = make()
    for name in ARMS:
        torch.manual_seed(36)
        net = Teaching(name)
        ids.append(net.student.edges[1].weight.detach().clone())
        task = page
        if COUNT[name]:
            source = torch.randint(256, (*page.source.shape, COUNT[name]), dtype=torch.uint8)
            task = page._replace(attention=source)
        torch.manual_seed(123)
        truth = torch.tensor([[6 * 96, 7 * 96, -1]])
        vals = update(net, bank, parameters(net, False), task, truth, 0.0003)
        assert all(v.isfinite().all() for v in vals)
        assert bool(vals[-1] > 0) == bool(COUNT[name])
        scores.append(vals[0])
        assert not torch.equal(net.student.edges[1].weight, ids[-1])
    assert all(torch.equal(x, ids[0]) for x in ids)
    assert all(torch.equal(x, scores[0]) for x in scores)
