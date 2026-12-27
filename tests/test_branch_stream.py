"""Physical input route, including unnamed ink, omissions and forged layouts."""

from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from PIL import Image
from equisymbol.branches import exchange


def test_sheet(tmp_path):
    # Opaque arbitrary marks with a transparent white surround after camera conversion.
    plane = np.full((32, 100), 255, np.uint8)
    plane[:10, 4:9] = 47
    plane[10:20, 9:11] = 0
    plane[8:18, 81:84] = 86
    image = Image.fromarray(plane)
    left, right = (2, 0, 11, 32), (80, 0, 84, 32)
    layout = SimpleNamespace(cells=[[left], [right]])
    raw = exchange.transmit(image, layout)
    assert tuple(raw.cells) == (left, right)
    with pytest.raises(ValueError):
        exchange.transmit(image, SimpleNamespace(cells=[[left]]))
    with pytest.raises(ValueError):
        exchange.restore(raw.geometry, raw.packet + b"!")
    for altered in (
        [(1, 0, 10, 32), right],
        [left, left],
        [left, (11, 0, 86, 32)],
        [left, (80, 0, 84, 31)],
    ):
        with pytest.raises(ValueError):
            exchange.restore(dict(raw.geometry, cells=altered), raw.packet)
    (Path(tmp_path) / "sheet.json").write_text(json.dumps(raw.geometry))
    (Path(tmp_path) / "sheet.eqg").write_bytes(raw.packet)
    assert np.array_equal(np.asarray(exchange.unpack(tmp_path).page), plane)


def test_gutters(monkeypatch):
    # Two tight lines form the passage. Three spaced single lines follow.
    rows = [(8, y, 48, y + 28) for y in (0, 34, 140, 230, 322)]
    p = np.full((360, 80), 255, np.uint8)
    for a, b, c, d in rows:
        p[b:d, a:c] = 0
    monkeypatch.setattr(
        exchange.camera, "geometry", lambda *args: (rows, np.ones((len(rows), 96)))
    )
    scan = exchange.fine_scan(None, Image.fromarray(p))
    assert scan.widths == (2, 1, 1, 1)
    assert scan.bands[0] == (0, 62)
    assert np.array_equal(
        np.asarray(exchange.transmit(Image.fromarray(p), scan).page), p
    )


def test_antialias():
    p = np.full((80, 100), 255, np.uint8)
    p[12:38, 4:10] = p[42:71, 5:8] = 14
    p[11, 3] = p[40, 4] = p[38, 5] = p[73, 6] = 241
    rows = [(3, 12, 10, 38), (5, 42, 8, 71)]
    sheet = Image.fromarray(p)
    assert exchange.fringe(sheet, rows) == [(3, 11, 10, 39), (5, 40, 8, 74)]
    p[40, 4] = 28
    assert exchange.fringe(Image.fromarray(p), rows)[-1][1] == 42
