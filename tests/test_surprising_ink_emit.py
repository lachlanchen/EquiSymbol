import io
import zipfile
import numpy as np
from PIL import Image
from research.surprising_ink import emit as e
from equisymbol.visual_dialogue import gap_decision as g


def test_actual_pixels_are_emitted():
    text = "人物水文"
    a = np.stack([[g.forms(g.stamp(c, f)) for c in text] for f in (0, 1)])
    palette = g.Palette(
        [0, *map(ord, text)], np.pad(a, ((0, 0), (1, 0), (0, 0), (0, 0)))
    )
    b = io.BytesIO()
    line = g.print_cells("人物", False)
    with zipfile.ZipFile(b, "w") as z:
        painter = e.Paint(palette, z)
        for cell in line.cells:
            painter.identify(cell, False)
        out = e.signed(g.Change(1, 4, -0.45), line, False, painter)
        assert out["forced"] == e.impression(g.print_cells("人文", False))
        assert out["output"] == e.impression(line)
        assert out["offer"]["site"] == 1
        assert e.signed(None, line, False, painter)["output"] == e.impression(line)
    with zipfile.ZipFile(b) as z:
        assert len(z.namelist()) == 3
        im = Image.open(io.BytesIO(z.read(out["offer"]["ink"] + ".png")))
        assert im.tobytes() == g.stamp("文", False).rgba


def test_windows_never_drop_a_long_document():
    batch = [{"source": "人" * i} for i in [5, 31, 64, 3204, 12, 31, 66]]
    folded = list(e.windows(batch))
    assert [entry for cells in folded for entry in cells] == batch
    assert folded[1] == [batch[3]]
