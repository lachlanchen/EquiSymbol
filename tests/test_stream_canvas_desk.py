"""Portal invariants under truly separate image prediction, reading and transport."""

from io import BytesIO
import orjson
from hashlib import sha256

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from radial import stream_canvas_desk as ui
from radial import stream_page_fill as fill
from research.stream_mixed_material import language


@pytest.fixture(scope="module")
def app():
    _, joint = language()
    desk = ui.Canvas(joint)
    torch.manual_seed(31415)
    cfg = fill.Configuration(depth=2, channels=16, restore=32, hidden=80, heads=2)
    eye = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval()
    desk.painter = fill.Restorer(eye, fill.Context(cfg).eval(), fill.Paint(cfg).eval())
    desk.interpreter = fill.Interpreter(fill.Names().eval())
    return desk


def call(app, cmd, **args):
    return orjson.loads(orjson.dumps(app.request(dict(op="canvas", step=cmd, **args))))


@pytest.mark.parametrize("kind", ["type", "shape"])
def test_page_and_stamp_independence(app, kind):
    setup = call(app, "source", kind=kind, line="成□。make □.")
    frames = setup["page"]["frames"]
    p = ui.receive(frames)
    assert len(setup["gaps"]) == 2 and p.fingerprint == setup["page"]["surface"]
    old = call(app, "paint", frames=frames, gaps=setup["gaps"])
    assert ui.receive(old["result"]["frames"]).take(old["positions"]) == fill.page_of(
        ui.raw(old["stamps"])
    )
    tile = ui.data(ui.png(Image.fromarray(np.arange(1024, dtype="u1").reshape(16, 16, 4))))
    inserted = call(app, "stamp", address=setup["gaps"][0], frames=frames, file=tile)
    same = call(app, "paint", frames=inserted["page"]["frames"], gaps=setup["gaps"])
    assert same["digest"] == old["digest"] and same["source"] != old["source"]
    ink = call(app, "read", stamps=old["stamps"], minimum=1.0)
    assert (
        ink["digest"] == old["digest"]
        and ink["names"] == [None, None]
        and ink["wire"]["images"] == [0, 1]
    )
    # No access to original, answer position, or question from the name path.
    with pytest.raises(ValueError, match="Unexpected content"):
        call(app, "read", stamps=old["stamps"], minimum=0.9, frames=frames)
    with pytest.raises(ValueError, match="Unexpected content"):
        call(app, "paint", frames=frames, gaps=setup["gaps"], line="abc")
    alt = ui.data(ui.png(Image.new("RGBA", (32, 16), (87, 87, 87, 255))))
    changed = call(app, "replace", frames=frames, positions=old["positions"], stamps=alt)
    assert changed["result"]["surface"] != old["result"]["surface"]
    assert call(app, "read", stamps=changed["stamps"], minimum=0)["confidence"] != ink["confidence"]
    assert ui.receive(changed["result"]["frames"]).cells[setup["gaps"][1]].pixels()[0, 0, 0] == 87


def test_preserve_unlisted(app):
    a = np.random.default_rng(160647).integers(0, 256, (25, 19, 4), dtype="u1")
    blob = ui.png(Image.fromarray(a))
    original = call(app, "source", kind="type", line="甲 □ A")
    record = call(app, "stamp", address=1, frames=original["page"]["frames"], file=ui.data(blob))
    before = record["page"]["frames"]
    result = call(app, "paint", frames=before, gaps=[2])
    frames = result["result"]["frames"]
    assert ui.receive(frames).cells[1].rgba == a.tobytes()
    serialized = call(app, "export", frames=frames, format="html")
    recovered = call(app, "source", kind="sheet", file=serialized["html"])
    assert recovered["page"]["frames"] == frames
    wire = call(app, "export", frames=frames, format="eqg")
    assert wire["images"] == [1, 2] and wire["bank"] == 2
    assert call(app, "source", kind="eqg", file=wire["eqg"])["page"] == recovered["page"]
    assert call(app, "source", kind="frames", frames=frames)["page"] == recovered["page"]
    direct = call(app, "source", kind="drawing", file=ui.data(blob))
    assert ui.receive(direct["page"]["frames"]).cells[0].rgba == a.tobytes()
    assert sha256(ui.raw(result["stamps"])).hexdigest() == result["digest"]
    redrawn = call(app, "paint", frames=before, gaps=[])
    assert redrawn["positions"] == list(range(5))


def test_rejected_input(app):
    for x in ["xxx", "===", " ", False, -4]:
        with pytest.raises(ValueError):
            ui.raw(x)
    for x in ([0, 0], [1, 0], [-1], [True], [2], None):
        with pytest.raises(ValueError):
            ui.cell_ids(x, 2)
    for im in [Image.new("RGB", (16, 16), "red"), Image.new("RGBA", (16, 16)), Image.new("L", (16, 15))]:
        with pytest.raises(ValueError):
            ui.read_marks(ui.png(im))
    b = BytesIO()
    Image.new("L", (16, 16)).save(b, "PNG", transparency=0)
    with pytest.raises(ValueError):
        ui.read_marks(b.getvalue())
    for bad in ("<script>alert(1)</script>", "wrong"):
        with pytest.raises(ValueError):
            call(app, "source", kind="sheet", file=ui.data(bad.encode()))
    with pytest.raises(ValueError):
        call(app, "source", kind="type", line="川" * (ui.SLOTS + 1))
    with pytest.raises(ValueError):
        call(app, "read", stamps="*", minimum=True)
