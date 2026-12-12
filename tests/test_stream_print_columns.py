import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace

from radial.stream_print_columns import Columns, Box, Policy, positions, consolidate, crops, read_boxes
from radial.stream_letterpress import CellVotes, deink
from radial.glyph_line import GlyphLine, LineConfig


def spread():
    a = []
    for cx in (22, 60, 92):
        for y in range(10, 330, 20):
            for delta in (-0.8, 0, 0.4):
                a.append((cx - 0.04 * y + delta, y + delta, 19, 19, 0.94))
    return np.random.default_rng(5).permutation(a)


def test_correct_skew_and_keep_margins():
    # The bottom moves farther than the normal column clustering threshold.
    data = consolidate(spread())
    assert len(data) == 48
    boxes = positions(data, (100, 330), Policy())
    assert len(boxes) == 48
    assert [i.column for i in boxes] == [0] * 16 + [1] * 16 + [2] * 16
    assert boxes[0].rect[2] == 100
    assert boxes[-1].rect[0] == 0
    assert all(boxes[i].rect[1] < boxes[i + 1].rect[1] for i in range(15))
    assert not positions(data[:3], (100, 330), Policy())


def test_shared_stream_and_anonymous_cell(tmp_path):
    a = Image.fromarray(np.random.default_rng(0).integers(0, 256, (330, 100, 4), dtype=np.uint8))
    reader = SimpleNamespace(alphabet="甲乙", emit=lambda s, **kw: SimpleNamespace(text=s, **kw))
    layer = Columns(reader, CellVotes(), Policy(omit=0.05))
    boxes = positions(consolidate(spread()), a.size, layer.policy)
    decoded = [(j % 2, 0.01 if j == 3 else 0.2) for j in range(48)]
    got = layer.capture(a, boxes, decoded)
    got.verify()
    assert got.folio.cells[3].suggested is None
    assert got.view.text == "甲乙甲\ufffc" + "甲乙" * 22
    assert got.original is a and got.plane is a and got.view.orientation.vertical
    assert got.folio.fingerprint == got.folio.strip_labels().fingerprint
    assert all(g.text is None for g in got.folio.cells)
    with pytest.raises(ValueError):
        layer.capture(a, boxes, decoded[1:])


def test_readout():
    ink = deink(Image.fromarray(np.random.default_rng(3).integers(0, 256, (205, 175), dtype=np.uint8)))
    boxes = [Box(rect, 0, 1.0) for rect in ((0, 4, 30, 80), (112, 22, 170, 80))]
    net = GlyphLine(LineConfig(groups=9, size=8)).eval()
    assert crops(ink, boxes, (24, -28)).shape == (2, 2, 1, 32, 40)
    p = list(read_boxes(net, ink, boxes, (24, -28)))
    full = list(read_boxes(net, ink, boxes, (24, -28), dense=True))
    assert len(p) == len(full) == 2
    for x, y in zip(p, full):
        assert x[0] == y[0] and x[1] == pytest.approx(y[1], abs=1e-13)


def test_inference_boundaries(tmp_path):
    from safetensors.torch import save_file
    from hashlib import sha256

    path = tmp_path / "toy"
    save_file(CellVotes().state_dict(), path)
    pin = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        Columns.load(None, path, pin[::-1], Policy())
    v = Columns.load(None, path, pin, Policy(scale=256))
    assert v.propose(Image.new("RGB", (219, 203), "white")).shape[1] == 5
    assert v(Image.new("L", (1, 13))) is None
    with pytest.raises(ValueError):
        Policy(views=(24, 100))


@pytest.mark.parametrize("value", [0, 255])
def test_blank_and_uniform_tiles(value):
    im = Image.new("L", (211, 65), value)
    assert not np.any(deink(im))
    assert len(consolidate(np.empty((0, 5)))) == 0
