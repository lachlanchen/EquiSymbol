from types import SimpleNamespace as NS
import json
import shutil
import subprocess
from PIL import Image
import pytest

from equisymbol import type_reader as app
from equisymbol.visual_dialogue import ink, volume, letterpress as lp, inline_reading


@pytest.mark.parametrize("ambiguous", [False, True])
def test_serialized_runs(monkeypatch, ambiguous):
    s = "A水"
    atlas = {ink.letter(g).digest: (g,) for g in s}
    if ambiguous:
        atlas[ink.letter("A").digest] = ("A", "Α")
    monkeypatch.setattr(lp, "alphabet", lambda: atlas)
    picture = lp.Glyph.from_image(Image.new("L", (26, 20), 41))
    table = NS(
        rows=[
            NS(ink=lp.Glyph.from_image(volume.strip(s)), reading=s),
            NS(ink=picture, reading=None),
        ]
    )
    table.receive = lambda g: volume.Table.receive(table, g)
    tray = lp.Tray.print(table)
    p = lp.Pen(tray)
    p.write([1, 2, 0], 1)
    p.write([0, 1, 3], 11)
    p.write([2, 1, 1], 1)
    reply = app.Return.check(p.finish(), tray)
    parts = [record for record, _ in inline_reading.runs(reply, table)]
    assert json.loads(json.dumps(parts)) == parts
    assert [r["address"] for r in parts] == [None, 2]
    assert [r["source_row"] for r in parts] == [1, 2]
    assert [r["start"] for r in parts] == [0, 2]
    assert parts[0]["letters"] == [None if ambiguous else "A", "水"]
    assert parts[0]["text"] == (None if ambiguous else s)
    assert reply.valid is not ambiguous
    assert reply.stop == "stop"
    assert reply.packet.ink.cells[-1] == picture
    assert lp.crop(lp.Folio(reply.packet.ink.cells[:2])) == table.rows[0].ink


def test_edition():
    html = app.material("index.html")
    script = app.material("app.js")
    assert b"source_row" in script and b"Invalid byte sequence" not in script
    assert b"individual letters" in html and b"can write words" not in html
    if shutil.which("node"):
        subprocess.run(["node", "--check"], input=script, check=True)
