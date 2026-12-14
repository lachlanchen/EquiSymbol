from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from radial import stream_page_fill as fill
from radial.stream_folio import Folio, Glyph


@pytest.fixture(scope="module")
def parts():
    torch.manual_seed(4274)
    cfg = fill.Configuration(depth=2, channels=16, restore=32, hidden=80, heads=2)
    eye = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval()
    restorer = fill.Restorer(eye, fill.Context(cfg).eval(), fill.Paint(cfg).eval())
    return restorer, fill.Interpreter(fill.Names().eval())


def picture(x):
    a = np.random.default_rng(x).integers(0, 256, (15, 21, 4), dtype=np.uint8)
    return Glyph(21, 15, a.tobytes())


def test_no_path_from_requested_cells(parts, monkeypatch):
    net, reader = parts
    page = Folio(tuple(picture(i) for i in range(10)))
    sites = [9, 0, 3]
    result = net.render(page, sites)
    for value in range(10):
        changed = Folio(
            tuple(
                replace(
                    picture(i + 10000 + value) if i in sites else g,
                    text="A",
                    suggested="B",
                    method="invalid-label",
                )
                for i, g in enumerate(page.cells)
            )
        )
        assert net.render(changed, sites) == result
    out = result.apply(page)
    assert fill.page_of(result.marks) == out.take(sites)
    assert fill.as_sheet(out.take(sites)) == result.marks
    assert [i for i, g in enumerate(out.cells) if g != page.cells[i]] == sorted(sites)
    alternate = net.render(page, [], sites=sites)
    assert alternate.marks != result.marks
    assert result.apply(page, alternate.marks) == alternate.apply(page)
    patch = fill.page_of(result.marks).take([2, 0, 1])
    assert result.apply(page, fill.as_sheet(patch)).take(sites) == patch
    orig = reader.read(result.marks)
    edit = reader.read(fill.as_sheet(patch))
    assert edit.text == "".join(orig.text[i] for i in (2, 0, 1))
    assert edit.suggestions(1) == (None, None, None)

    def fail(_):
        pytest.fail("No optical work permitted on erased cells")

    monkeypatch.setattr(fill, "glyph_views", fail)
    assert len(net.render(page, range(len(page))).order) == len(page)


def test_hidden_and_visible_match_full_at_same_precision(parts):
    model, decoder = parts
    a = Folio(tuple(picture(i) for i in (1, 2, 3, 4, 5, 5)))
    choices = (3, 4, 1)
    g = model.render(a, (3,), sites=choices)
    with torch.inference_mode():
        x = torch.zeros(1, 8, 384)
        x[0, 1:-1] = fill.optical(model.eye, a, set())
        roles = torch.tensor([[1, 0, 0, 0, 2, 0, 0, 1]])
        wanted = model.context(x, roles)
        paint = model.canvas(wanted[:, [4, 5, 2]])
        z = decoder.net(paint)
        indices, scores = fill.Names.interpret(decoder.net, fill.read_sheet(g.marks))
        assert torch.equal(fill.read_sheet(g.marks).flatten(1).float() / 255, paint[0])
        assert torch.equal(z[0], decoder.net(paint[0]))
        assert decoder.read(g.marks).scalar == tuple(map(fill.join, indices.tolist()))
        assert decoder.read(g.marks).logp == tuple(scores.tolist())


def test_long_pages_and_partial_window(parts):
    for n in range(1, 4097):
        blocks = list(fill.spans(n))
        assert blocks[0][0] == blocks[0][2] == 0 and blocks[-1][1] == n and blocks[-1][3] == n + 2
        prev = 0
        for left, right, start, end in blocks:
            assert (
                left == prev
                and start <= left + 1 <= right < end
                and start % 4 == 0
                and end - start <= 768
            )
            prev = right
    net, _ = parts
    for n in (1, 7, 767, 768, 770, 1535, 4096):
        p = Folio((picture(10),) * n)
        top = tuple(range(n - 1, -1, -127))
        assert net.render(p, top).apply(p).take(top) == fill.page_of(net.render(p, top).marks)


def test_non_greyscale_or_invalid_wire(parts):
    model, head = parts
    with pytest.raises(ValueError):
        head.read(b"")
    for shape, mode in [((15, 16), "L"), ((16, 17), "L"), ((16, 16), "RGB")]:
        buf = BytesIO()
        Image.new(mode, shape).save(buf, "PNG")
        with pytest.raises(ValueError):
            head.read(buf.getvalue())
    page = Folio((picture(1),) * 5)
    with pytest.raises(ValueError):
        fill.as_sheet(page)
    invalid = Folio((Glyph(16, 16, b"\xff\xff\xff\x00" * 256),))
    with pytest.raises(ValueError):
        fill.as_sheet(invalid)
    for slots in ((1, 1), (True,), (-1,), (5,), (None,), ()):
        with pytest.raises(ValueError):
            model.render(page, slots)
    mark = model.render(page, [0, 2])
    with pytest.raises(ValueError):
        mark.apply(page, model.render(page, [1]).marks)
    with pytest.raises(ValueError):
        mark.apply(page.take([0, 1, 2]))
