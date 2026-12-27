from itertools import combinations_with_replacement
import numpy as np
from PIL import Image
import torch
from torch import nn
from research.ink_span import fit, course, sheets, optics
from equisymbol.ink_span import camera, interval, context, eye
from equisymbol.ink_span.answer import Model
from equisymbol.visual_dialogue import print_run, reading
from research.twin_print import draw
from io import BytesIO


def test_regions_all():
    rng = np.random.default_rng(752)
    for n in range(9):
        for x in (
            rng.normal(size=(n, 5)),
            rng.integers(-1, 2, (n, 5)),
            np.zeros((n, 5)),
        ):
            cuts, value = interval.partition(x)
            best = max(
                sum(x[k, r] for k, r in enumerate(y))
                for y in combinations_with_replacement(range(5), n)
            )
            assert np.isclose(value, best)
            assert np.isclose(
                sum(x[i:j, l].sum() for l, (i, j) in enumerate(zip(cuts, cuts[1:]))),
                best,
            )


def test_windows_and_ties():
    rng = np.random.default_rng(178)
    for n in (1, 7, 128, 512, 1443):
        for q in (1, 128):
            w = list(interval.windows(n, q))
            assert all(b - a + q + 3 <= 512 for a, b in w)
            assert all(
                any(a <= i and min(i + 128, n) <= b for a, b in w) for i in range(n)
            )
            x, y = rng.integers(0, 500, size=(2, n))
            i, j, val = interval.choose([(a, x[a:b], y[a:b]) for a, b in w])
            assert (val, -i, -j) == max(
                (x[u] + y[t], -u, -(t + 1))
                for u in range(n)
                for t in range(u, min(n, u + 128))
            )


def test_original_print_returns_every_stroke_once():
    for layout in draw.LAYOUTS:
        p, q = "同一頁，show 小美。", "說出名字？"
        page, m = sheets.form(p, q, layout)
        assert page.convert("RGB").tobytes() == draw.page(p, q, layout).tobytes()
        matrix = camera.line_array(page)
        locate = [x.box for x in m if x.box[1] == 0]
        centers = [(a + b) // 2 for a, _, b, _ in locate]
        widths = [b - a for a, _, b, _ in locate]
        intervals = camera.split_line(matrix[0], centers, widths)
        for (a, _, b, _), (u, v) in zip(locate, intervals, strict=True):
            assert np.all((matrix[0, :, a:u] == 0)) and a <= u < v <= b
            assert np.all((matrix[0, :, v:b] == 0))
        (mp, sites, s), why = course.supervision(m, 9, 11)
        assert (
            why is None
            and "".join(item.ch for item in mp[s[0] + s[2] : s[0] + s[3] + 1]) == "小美"
        )


def test_seams_empty_and_overlapping():
    raw = np.zeros((32, 53), np.uint8)
    assert camera.split_line(raw, [3], [8]) == []
    raw[:, 2:20] = 255
    raw[5, 26:35] = 128
    for w in ([8, 13, 30, 25], [20, 20, 20, 12]):
        boxes = camera.split_line(raw, [4, 13, 21, 31], w)
        total = np.zeros_like(raw, dtype=np.int16)
        for (a, b), c in zip(boxes, [4, 13, 21, 31], strict=True):
            assert 0 <= a < b <= 53
            total[:, a:b] += raw[:, a:b]
        assert np.array_equal(total, raw)


def test_network_gradients():
    torch.manual_seed(32)
    v = eye.Eye(101)
    bank = optics.Bank(
        torch.randint(0, 256, (4, 101, 32, 32), dtype=torch.uint8),
        torch.randint(4, 33, (4, 101)),
        torch.arange(9),
        torch.arange(12),
    )
    z = optics.batch(bank, 4, 12)
    loss, info = optics.cost(v, z)
    loss.backward()
    assert torch.isfinite(info).all() and info[-1] == 1
    p = v.read(v.basis[:10].detach())
    assert (
        torch.allclose(p.sum(1), torch.ones(10)) and torch.isfinite(v.basis.grad).all()
    )
    loss, info = optics.region_loss(eye.Regions(), bank, v.keys().detach(), 72)
    loss.backward()
    assert torch.isfinite(info).all()


def test_mask_blocks_and_packing():
    rows = torch.tensor([[0, 0, 0, 2, 5, 0, 3], [0, 1, 7, 1, 2, 1, 1]])
    seeds = torch.Generator().manual_seed(2)
    g = fit.pack(rows, 16, seeds)
    assert g["hide"].sum().item() == 7
    assert torch.equal(g["hide"], g["valid"])
    assert g["labels"].tolist() == [[4, 7], [4, 4]]
    assert g["offsets"][g["visible"]].tolist() == list(range(10))
    assert g["live"].sum(1).tolist() == [10, 6]
    m = context.Reader(4, 1)
    enc = nn.ModuleDict(dict(eye=eye.Eye(4)))
    with torch.no_grad():
        m.directions.normal_()
        m.marker.normal_()
    x, clean = fit.inputs(
        g, torch.randn(10, 96), enc, m, torch.full((10,), 4), torch.randn(105, 768)
    )
    for active in (False, True):
        m.zero_grad(set_to_none=True)
        loss, info = fit.pair(
            m.reader, m.reader, x, clean, g, m.marker[3], active, "cpu"
        )
        loss.backward()
        assert torch.isfinite(m.reader.ends.weight.grad).all()
        assert torch.isclose(loss, info[0] + active * info[1])


def test_detected_source_cut_roundtrip():
    page = draw.page("去年下雨。", "哪天？", "proportional")

    class Synthetic(nn.Module):
        def __init__(self):
            super().__init__()
            self.basis = nn.Parameter(torch.eye(96))

        def keys(self):
            return self.basis

        def read(self, v, hard):
            return v

        def forward(self, row):
            n, k, w = row.shape
            box = row.new_full((n, w // 4, 37), -1, dtype=torch.float32)
            box[:, 3::6, 0] = 1
            box[..., 1] = 1
            box[..., 5 + 23] = 1
            return box, row.new_zeros((n, w // 4, 96), dtype=torch.float32)

    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("directions", torch.eye(96))

        def passage(self, p, q):
            return 0, 3, 2.0

    net = Model(nn.ModuleDict(dict(eye=Synthetic())), Language())
    result = net.read(page, page)
    assert result.status == "complete"
    cells = reading.opaque(result.eqg)
    assert len(cells) == 3
    assert cells == print_run.recover(Image.open(BytesIO(result.png)), result.places)
    for m, box in zip(cells.cells, result.passage[:3], strict=True):
        assert m.rgba == page.crop(box).convert("RGBA").tobytes()
