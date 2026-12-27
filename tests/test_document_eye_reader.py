import numpy as np
import torch
import pytest
from PIL import Image
from equisymbol.document_eye import reader as m, observe as v, overlap as ov
from equisymbol.ink_span.context import Reader
from research.document_eye import learner as u


def prior():
    torch.manual_seed(61)
    model = Reader(12, depth=1)
    model.directions.normal_(mean=0.00, std=0.08)
    model.marker.normal_(mean=0.00, std=0.08)
    return model


def test_padding_and_break():
    net = m.PageReader(prior()).eval()
    p = v.sharp(np.arange(392) % 10)
    q = v.sharp([1, 7])
    a = m.batch([p], [q], "cpu")
    b = m.batch([v.sharp([1, 4, 2]), p], [v.sharp([1, 1, 1, 6, 5, 4, 9]), q], "cpu")
    with torch.no_grad():
        za, ea, ha = net(a)
        zb, eb, hb = net(b)
        torch.testing.assert_close(ha[0, :392], hb[1, :392], atol=4e-6, rtol=4e-6)
        torch.testing.assert_close(za[0, :392], zb[1, :392], atol=4e-6, rtol=4e-6)
        torch.testing.assert_close(ea[0, :392], eb[1, :392])
        for offset, count in [(0, 384), (384, 8)]:
            dirs = m.mixture(net.prior, a.page)[0, offset : offset + count]
            question = m.mixture(net.prior, a.question)[0]
            marker = net.prior.marker
            seq = torch.cat((marker[1:2], question, marker[2:3], dirs, marker[2:3]))
            segment = torch.arange(len(seq)) >= 4
            z, _ = net.prior.reader(seq[None], segment[None].long())
            torch.testing.assert_close(
                z[0, 4:-1], ha[0, offset : offset + count], atol=4e-6, rtol=4e-6
            )


@pytest.mark.parametrize("kind", ["field", "predict"])
def test_update_and_teacher(kind):
    n = 117
    model = m.PageReader(prior())
    expert = u.Expert()
    image = v.sharp(np.arange(n) % 11)
    full = np.stack((np.arange(n) % 10, np.arange(n) % 4 < 1), axis=-1)
    bundle = u.package([image], [v.sharp([3, 1, 0])], [full], "cpu")
    missing = u.occlude(bundle.data, torch.Generator().manual_seed(35))
    assert 0 < missing.sum() < n
    teacher = prior() if kind == "predict" else None
    err, metrics = u.loss(
        model, expert, teacher, bundle, missing, u.features("cpu"), True, False
    )
    err.backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters()
    )
    assert metrics[-1] == 30 and metrics[-3] == n
    assert float(metrics[4] > 0) == int(teacher is not None)
    if teacher:
        assert all(t.grad is None for t in teacher.parameters())
        assert all(t.grad is not None for t in expert.parameters())
    assert int(missing.view(-1)[n:].sum()) == 0


def test_recover_discontinuous():
    gt = np.array([2, 4, 9, 15, 18])
    p = np.zeros(20)
    p[gt] = 1
    h = p[:, None] * ov.phi(len(gt))
    z = m.decisions(p, h)
    for k in ("grid", "mean", "threshold"):
        np.testing.assert_equal(z[k], gt)
    assert not np.array_equal(z["continuous"], gt) and np.all(
        np.diff(z["continuous"]) == 1
    )
    for n in [4, 31, 511, 755, 8192]:
        p = np.zeros(n)
        j = m.decisions(p, np.zeros((n, 14)))
        assert (
            len(j["threshold"]) == 0
            and j["grid"].tolist() == [0]
            and j["continuous"].tolist() == [0]
        )


def test_nothing_outside():
    a = np.zeros((36, 48, 3), np.uint8)
    a[5:28, 6:22] = np.arange(23)[:, None, None] * 11
    aa = Image.fromarray(a).crop((6, 5, 22, 28))
    b = np.where(a == 0, 255, a)
    b[5:28, 6:22] = a[5:28, 6:22]
    bb = Image.fromarray(b).crop((6, 5, 22, 28))
    other = Image.new("RGB", (50, 4), "blue")
    g = v.flattened([aa, other, bb])
    np.testing.assert_equal(g[0], g[2])
    assert g[0].min() == 0 and g[0].max() == 242
    np.testing.assert_equal(g[0], v.flattened([aa])[0])


def test_groups():
    rng = np.random.default_rng(831)
    n = rng.integers(1, 8193, (300, 2))
    epochs = list(u.schedule(n, u.BUDGET))
    for i, groups in enumerate(epochs):
        for x in groups:
            windows = np.ceil(n[x, i % 2] / m.WINDOW)
            assert len(set(windows)) == 1 and (windows.sum() <= u.BUDGET or len(x) == 1)
    assert epochs == list(u.schedule(n, u.BUDGET))
