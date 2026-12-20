import torch
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import fovea as f, shape_names as s, ink
from research.visual_focus.questions import imprint


def test_point_mass_offsets_and_null():
    net = f.PointNet()
    x, w = f.grid(
        [Image.new("RGB", (81, 67), "black"), Image.new("RGB", (241, 139), "white")]
    )
    logits, loc = net(x.float() / 255, w)
    n = logits.size(1) - 1
    assert torch.isfinite(logits[0, :-1]).sum() == 11 * 9
    assert torch.isfinite(logits[1, :-1]).sum() == 31 * 18
    assert logits[:, -1].eq(0.0).all()
    assert loc.size() == (2, n, 2)
    loss, _, _ = f.loss(
        logits, loc, torch.tensor([[48.0, 37.5], [-1.0, -1.0]]), x.shape[-1] // 4
    )
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    net.eval()
    assert len(f.pinpoint(net, [ink.snapshot("book")])) == 1


def test_local_mean_distant_second_and_zero():
    pts = torch.tensor([[[1.0, 4.0], [8.0, 2.0], [128.0, 12.0]]])
    px = torch.log(torch.tensor([[0.4, 0.2, 0.1, 0.3]]))
    (where,) = f.decode(px, pts)
    assert (
        where.accepted and np.isclose(where.x, 10 / 3) and np.isclose(where.weight, 0.6)
    )
    (where,) = f.decode(torch.tensor([[-1e5, -1e5, -1e5, 0.0]]), pts)
    assert not where.accepted and np.isfinite(where.x)


def test_shape_address():
    labels, faces, shapes = zip(*s.printed("牛午叶马马未末土士十"))
    ref = s.Alphabet.make(labels, np.asarray(faces), np.asarray(shapes))
    for serif in [True, False]:
        for damage in (0, 15, 24):
            im, pt = imprint("牛：", serif, damage, 0)
            matched = ref.read(im, pt[0] + 2, pt[1] - 1)
            assert matched.title == "牛" and matched.score >= 0.82
            box, picture = f.extract(im, matched.x, matched.y)
            assert (
                picture.original().tobytes() == im.crop(box).convert("RGBA").tobytes()
            )
            assert picture == picture.anonymous()
    assert ref.read(Image.new("L", (48, 54), 255), 24, 28).title is None


def test_physical_alias_declines_even_if_other_shortlist_entries_win_ties():
    shapes = np.stack([next(s.printed(["正"]))[2]] * 10)
    ref = s.Alphabet.make("牛午叶马天未末土士十", np.zeros(10, bool), shapes)
    im, p = imprint("正", False, 0, 0)
    assert len(ref.aliases) == 10 and ref.read(im, *p).title is None
