"""Photographed hollow-square cues and label-independent optical completion."""

import numpy as np
from PIL import Image, ImageDraw
import torch
import pytest
from equisymbol import write_phrase as w


def square(j, full=False):
    img = Image.new("L", (27, 39), 239)
    draw = ImageDraw.Draw(img)
    draw.rectangle((3, 8, 24, 30), outline=20, width=2, fill=0 if full else None)
    return w.Glyph.from_image(img.rotate(j, resample=Image.Resampling.BILINEAR))


def test_box():
    marks = w.Folio(
        (square(2), square(0, True), square(2), square(3), square(-1), square(0))
    )
    line = w.read_gap.Scan(marks, (None,) * len(marks), False, "camera")
    assert w.locate(line, 4) == 3
    assert not w.frame(marks.cells[1])
    wrong = w.read_gap.Scan(
        w.Folio(marks.cells + marks.cells), (None,) * 12, False, "camera"
    )
    with pytest.raises(ValueError):
        w.locate(wrong, 4)


def tiny():
    torch.manual_seed(11)
    forms = np.asarray(
        [
            np.stack(
                [np.zeros((20, 20), np.uint8)]
                + [w.g.forms(w.g.stamp(x, i)) for x in ("水", "鸟", "看")]
            )
            for i in (0, 1)
        ]
    )
    palette = w.g.Palette([0, ord("水"), ord("鸟"), ord("看")], forms)
    assets = {}
    for i in (0, 1):
        assets["alphabet" + str(i)] = np.array(["", "水", "鸟", "看"])
        assets["pictures" + str(i)] = forms[i]
        assets["phrases" + str(i)] = np.asarray([[2, 3, 1, 2], [3, 3, 2, 1]])
    net = w.p.Writer(
        2, w.p.Shape(width=16, heads=2, hidden=24, side=20, classes=4, blocks=1)
    )
    return w.Reader(net, palette, assets)


def test_public_method_hides_slots_and_preserves_sources(tmp_path):
    reader = tiny()
    scan = reader.view("text", "水鸟□□□□水鸟")
    result, choice, info = reader.write(scan)
    assert info["first"] == 3 and len(choice) == 4
    assert (
        result.cells[:2] == scan.marks.cells[:2]
        and result.cells[-2:] == scan.marks.cells[-2:]
    )
    altered = reader.view("text", "水鸟看鸟看鸟水鸟")
    assert reader.write(altered, slot=3)[1] == choice
    with pytest.raises(ValueError):
        reader.write(altered)
    supplied = [reader.view("text", text) for text in ("鸟看水鸟", "口口口口")]
    output, ink, details = reader.write(scan, options=supplied)
    assert (
        details["free"] == info
        and ink == supplied[0].marks
        and details["selected"] == 1
    )
    assert output.cells[2:6] == ink.cells
    assert details["log_probabilities"][1] is None
    out = tmp_path / "verified"
    wrote = w.read_gap.publish(out, scan, (result, choice, info))
    assert wrote["gap"]["marks"] == [a.digest for a in choice.cells]


def test_actual_minimal_tensor_selection(tmp_path):
    from safetensors.torch import save_file

    reader = tiny()
    name = tmp_path / "state"
    save_file(reader.writer.state_dict(), str(name))
    small = w.read_state(name, False)
    assert w.checksum(small) != w.checksum(w.read_state(name, True))
    assert not any(k.startswith("table.") for k in small)
