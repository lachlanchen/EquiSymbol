from equisymbol import read_gap as api
from equisymbol.visual_dialogue.gap_reader import GapReader, Shape
import torch
import numpy as np
import pytest
import json
from radial.ilm.tokens import vocabulary


def small():
    s = Shape(width=32, heads=4, blocks=2, classes=6, hidden=64, steps=8)
    words = "水山火一二"
    views = np.asarray(
        [[api.g.forms(api.g.stamp(c, f)) for c in words] for f in (0, 1)]
    )
    palette = api.g.Palette(
        [0, *map(ord, words)], np.pad(views, ((0, 0), (1, 0), (0, 0), (0, 0)))
    )
    model = GapReader(s)
    with torch.no_grad():
        model.output.bias[1] = 1.9
    return api.Reader(model, palette)


def test_no_self_output_and_opaque(tmp_path):
    m = small()
    seq = m.view("text", "山火一二木")
    assert seq.names[-1] is None
    candidate = m.predict(seq, 2)
    other = m.predict(m.view("text", "山一一二木"), 2)
    assert candidate == other
    assert candidate[0].cells[-1] == seq.marks.cells[-1]
    for i in (-1, 0, 6):
        with pytest.raises(ValueError):
            m.predict(seq, i)
    for i in (1, 8, 9, 10, 15):
        r = m.predict(m.view("text", "山火一二木" * 3), i)
        assert r[2]["window"][0] <= i <= r[2]["window"][1]
    out = tmp_path / "out"
    record = api.publish(out, seq, candidate)
    assert record["unresolved"] == 1
    for name in ("answer", "source", "alternatives"):
        a = m.view("image", out / (name + "-cells.png"))
        b = m.view("glyphs", out / (name + ".eqg"))
        assert a.marks == b.marks
    with pytest.raises(FileExistsError):
        api.publish(out, seq, candidate)


def test_unknown_top_keeps_source():
    m = small()
    with torch.no_grad():
        m.net.output.bias[0] = 30
    word = m.view("text", "山火水")
    out, _, rec = m.predict(word, 1)
    assert out == word.marks and rec["no_drawing"]


def test_token_path(tmp_path):
    m = small()
    f = tmp_path / "tokens.json"
    units = vocabulary().encode("水山一")
    f.write_text(json.dumps({"vocabulary": "native", "ids": units}))
    text = m.view("text", "水山一")
    actual = m.view("tokens", f)
    assert text.marks == actual.marks
