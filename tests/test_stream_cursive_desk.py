from dataclasses import asdict
import torch
import numpy as np
from PIL import Image
import pytest
from test_stream_written_page import Sensor, glyphs, action
from radial import stream_cursive_desk as desk, stream_written_page as w
from radial import stream_visible_steps as steps
from radial.stream_ink_sheet import sheet, unpack


def cases():
    first = glyphs()
    extra = []
    rng = np.random.default_rng(12321)
    for height, width in ((1, 8), (13, 137), (48, 48), (23, 12), (7, 9), (14, 1), (2, 2)):
        raw = rng.integers(0, 256, (height, width, 4), dtype="u1")
        extra.append(w.Glyph.from_image(Image.fromarray(raw)))
    large = w.Folio(tuple(extra) + first.cells * 2)
    return (w.Page.query(first), w.Page.query(first, passage=large)), first


@pytest.mark.parametrize("native", [True, False])
def test_zero_overhead_readout(native):
    pages, _ = cases()
    old = w.observe(Sensor().eval(), pages, "cpu")
    sensor = desk.Window(compiled=native, maximum=2)
    small = sensor.observe(pages, "cpu")
    assert torch.equal(old.roles, small.roles)
    assert torch.equal(old.pixels[..., 128:], small.pixels[..., 128:])
    assert not small.pixels[..., :128].count_nonzero()
    again = sensor.observe(pages, "cpu")
    assert torch.equal(again.pixels, small.pixels)
    assert sensor.info()["hits"] == 2 and sensor.info()["items"] == 2
    sensor.clear()
    assert sensor.info()["payload"] == sensor.info()["items"] == 0


def create(arm="tied"):
    torch.manual_seed(desk.SEED)
    return desk.Writer(desk.Cursive(arm).requires_grad_(False).eval())


def test_prefix_preserves_photos_without_readings():
    pages, chars = cases()
    sensors = desk.Window(compiled=False)
    mixed = steps.Emission((action(w.pen.DRAW), action(w.pen.LIFT, 2, 3), action(w.pen.HALT)), "eos")
    result = w.Answer.render(pages[0], mixed)
    assert result.cells.cells[1:] == chars.strip_labels().cells
    saved = w.reenter(unpack(sheet(result.cells)), w.boundary(result.parts))
    history = (w.FIND, *saved, w.FIELD)
    a = w.feedback(Sensor().eval(), history, "cpu")
    b = desk.feedback(sensors, history, "cpu")
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    writer = create()
    view = w.interpret(result, writer)
    assert view.routes == ("interpreted", "original", "original")
    assert view.names[1:] == (None, None)
    assert view.project(minimum=0)[1:] == "\ufffc\ufffc"
    assert isinstance(view.names[0], str)
    assert len(view.names[0]) == 1
    out = writer.write(pages[0], prefix=saved, maximum=6, sensor=sensors)
    for p in writer.model.readout.parameters():
        p.fill_(float("nan"))
    assert writer.write(pages[0], prefix=saved, maximum=6, sensor=sensors) == out


def test_configuration_is_json_safe():
    import json

    for mode in desk.ARMS:
        m = create(mode).model
        cfg = asdict(m.cfg)
        assert json.loads(json.dumps(cfg)) == cfg
        assert m.sizes()["total"] <= 562000
    with pytest.raises(ValueError):
        desk.Writer(desk.Cursive())
    with pytest.raises(ValueError):
        desk.Window(capacity=0)
    with pytest.raises(ValueError):
        desk.release("../../", "pin")
