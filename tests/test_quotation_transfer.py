from PIL import Image
import pytest
import torch

from equisymbol.answer_ink import Reader, samples
from radial.stream_folio import Folio, Glyph
from research.quotation_transfer import press, train


def blank(n):
    tile = Glyph.from_image(Image.new("L", (8, 8), 255))
    return Folio((tile,) * n)


def test_one_image_per_position():
    s = "16.42 -3 中文\U0010ffff"
    p = press.Press(tuple(dict.fromkeys(press.TEACH + press.TEST)))
    x = blank(len(s))
    assert set(press.TEACH) & set(press.TEST) == {"original"}
    for k in p.views:
        y = p.print(k, x, s)
        assert y == y.strip_labels() and len(y) == len(s)
        if k == "original":
            assert y == x
        else:
            assert p.counts[k]["missing"] == 1
            if k != "serif":
                assert p.counts[k]["fallback"] >= 2
    assert p.print("serif", x, s) == press.Typeface().paint(s)
    assert len(set(p.print("mixed", blank(12), "6" * 12).cells)) == 6
    assert not torch.equal(
        samples(p.print("slanted", x, s)), samples(p.print("mono", x, s))
    )
    with pytest.raises(ValueError):
        p.print("mono", x, "x")
    for b in (True, False):
        assert press.provenance(b)["fonts"]


def test_masked_cost_and_teacher():
    torch.set_num_threads(1)
    torch.manual_seed(1200407)
    net = Reader()
    x = torch.randn(2, 5, 4, 151)
    m = torch.tensor([[True, True, True, True], [True, False, False, False]])
    t = train.project(net, x, m)
    assert t.shape == (2, 4, 32) and not t.requires_grad
    assert torch.equal(net.read(t), net(x[:, 0], m))
    assert train.penalty(torch.zeros_like(t), torch.ones_like(t), m).item() == 1
    w = torch.zeros_like(t)
    w[1] = 2
    assert train.penalty(torch.zeros_like(t), w, m).item() == 2
    v = train.penalty(train.hidden(net, x[:, 1], m), t, m)
    v.backward()
    assert net.eye[0].weight.grad.abs().sum() > 0
    assert net.read.weight.grad is None


def test_matched_cycle_and_restored_parent():
    from safetensors.torch import save

    for i in range(350):
        assert sorted([(train.phase(i) + j) % 5 for j in range(5)]) == list(range(5))
    torch.manual_seed(train.original.SEED)
    h = train.c.digest(save(Reader().state_dict()))
    assert (
        h
        == train.c.read(train.original.WEIGHTS / "fit.json")["logs"]["visual"][
            "initial"
        ]
    )
