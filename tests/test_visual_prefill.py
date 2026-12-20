from contextlib import contextmanager
from types import SimpleNamespace
import pytest
import torch
from torch import nn

from equisymbol.visual_dialogue.second_look import PhotoUpdate, SecondLook
from research.visual_prefill.learn import anchors, rate, ReaderTraining, contrast


def fixture():
    torch.manual_seed(107)
    model = SecondLook(20, 24, 3)
    with torch.no_grad():
        model.write.weight.normal_()
    return model


def test_prompt_is_bidirectional_but_not_an_answer_reader():
    x = torch.randn(2, 13, 20, requires_grad=True)
    model = fixture()
    y, z, m = model(x, [6, 11])
    assert torch.equal(y[~m], x[~m])
    assert torch.equal(z[~m], torch.zeros_like(z[~m]))
    assert (
        (y - x).abs() <= 0.25 * x.square().mean(-1, keepdim=True).sqrt() + 1e-6
    ).all()
    changed = x.detach().clone()
    changed[~m] = torch.nan
    later, w, _ = model(changed, [6, 11])
    assert torch.equal(later[m], y[m]) and torch.equal(w, z)
    y[0, 0, 0].backward()
    assert x.grad[0, 5].abs().max() > 0
    assert x.grad[~m].abs().max() == 0
    assert x.grad[1].abs().max() == 0


def test_mask_and_position_shift():
    x = torch.randn(2, 9, 20)
    model = fixture()
    before = SecondLook(20, 24, 3)
    assert torch.equal(before(x, [7, 6])[0], x)
    for invalid in [[], [1], [0, 8], [5, 10], [4.5, 6]]:
        with pytest.raises(ValueError):
            model(x, invalid)
    left = torch.stack([row.roll(9 - n, 0) for row, n in zip(x, [7, 6])])
    a, _, right_mask = model(x, [7, 6])
    b, _, left_mask = model(left, [7, 6], left=True)
    torch.testing.assert_close(a[right_mask], b[left_mask])
    torch.testing.assert_close(model(x[:1, :7], [7])[0][0], b[0, -7:])


class Plain:
    @contextmanager
    def apply_to(self, trunk):
        yield


def test_once_per_cache_and_cleanup():
    model = fixture().eval()
    layer = nn.Identity()
    lm = SimpleNamespace(
        layers=[nn.Identity(), layer] + [nn.Identity() for _ in range(9)]
    )
    root = SimpleNamespace(
        language_model=lm,
        config=SimpleNamespace(
            vision_config=SimpleNamespace(deepstack_visual_indexes=[])
        ),
    )
    attached = PhotoUpdate(Plain(), model, [3, 8])
    x = torch.randn(2, 8, 20)
    with attached.apply_to(root):
        assert not torch.equal(layer(x), x)
        assert torch.equal(layer(x[:, :1]), x[:, :1])
        assert torch.equal(layer(x), x)
    with pytest.raises(ValueError), attached.apply_to(root):
        layer(x[:, :6])
    assert torch.equal(layer(x), x) and not layer._forward_pre_hooks
    with pytest.raises(RuntimeError), attached.apply_to(root):
        pass
    assert not layer._forward_pre_hooks


def test_teacher_suffix_is_not_a_target():
    ids = [100, 200, *range(10), 101, 102, 103]
    assert anchors(ids, list(range(10))) == [3, 4, 5, 6, 8, 9, 10, 11]
    for seq in [[], list(range(17)), list(range(7))]:
        with pytest.raises(ValueError):
            anchors(ids, seq)
    with pytest.raises(ValueError):
        anchors(ids * 2, list(range(10)))
    assert rate(96) == 0.0004 and rate(2048) == pytest.approx(0.00004)


def test_detached_hidden_view():
    net = ReaderTraining(20, 24, 3)
    x = torch.randn(4, 17, 20, requires_grad=True)
    y = torch.randn(4, 8, 20, requires_grad=True)
    center = torch.randn(20, requires_grad=True)
    _, z, m = net.reader(x, [10, 11, 12, 17])
    P = net.predict_typed(z, m)
    loss, hits = contrast(P, y, center)
    assert torch.isfinite(loss) and 0 <= hits <= 32
    loss.backward()
    assert y.grad is None and center.grad is None
    assert net.reader.project.weight.grad.abs().sum() > 0
    assert net.reader.write.weight.grad is None
    assert x.grad[~m].abs().max() == 0
    perfect = torch.eye(16).reshape(2, 8, 16)
    loss, hits = contrast(perfect, perfect, torch.zeros(16))
    assert hits == 16 and loss < 0.001
