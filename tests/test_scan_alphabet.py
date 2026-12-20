"""Anonymous heading and scan controls. Private inputs are never opened here."""

from dataclasses import replace
from io import BytesIO
import json

from PIL import Image, ImageDraw
import pytest

from equisymbol import scan_alphabet as s
from equisymbol.visual_dialogue import network
from research.scan_alphabet import choose
import test_visual_dialogue_session as small

caller = small.caller


def fixture():
    page = Image.new("RGB", (345, 333), "white")
    pen = ImageDraw.Draw(page)
    items = []

    def cut(box):
        return s.Glyph.from_image(page.crop(box), box=box)

    for i in range(3):
        y = i * 100 + 5
        pen.line((12, y + 20, 224, y + 24 + i * 8), width=3, fill=(0, 108 + i * 20, 12))
        pen.rectangle((249 + i, y + 4, 256, y + 16), fill="black")
        pen.rectangle((258, y + 26, 259 + i, y + 37), fill="black")
        items.append(
            s.Item(
                cut((11, y, 231, y + 46)),
                cut((240, y + 1, 270, y + 43)),
                s.Folio(
                    (cut((247, y + 4, 262, y + 17)), cut((252, y + 25, 264, y + 38)))
                ),
            )
        )
    return s.Leaf(page, 0, tuple(items), "ready", False)


def test_horizontal():
    f = fixture()
    h = f.arrange()
    v = f.arrange("vertical")
    assert h.keys[0].width > h.keys[0].height and v.keys[0].width < v.keys[0].height
    assert h.render()[0] != v.render()[0]
    assert h.render(labels=False) == v.render(labels=False)
    assert h.table == v.table
    assert f.arrange("rotate").table == h.table.rotated()
    shifted = f.arrange("shift")
    assert shifted.table == h.table and shifted.keys == h.keys[1:] + h.keys[:1]
    assert h.keys == f.arrange().keys
    assert not any(i.reading for i in h.table.rows)
    with pytest.raises(ValueError):
        f.arrange("spelling")
    with pytest.raises(ValueError):
        replace(f, plane=Image.new("RGB", f.plane.size, "white"))
    assert replace(f, recognized=True).arrange("spelling").keys == (None, None, None)
    absent = replace(f, status="no_column", items=())
    with pytest.raises(ValueError):
        absent.arrange()


def test_boundaries():
    leaf = fixture()
    board = leaf.arrange()
    row, files = s.materials(leaf, board)
    assert len(row["rows"]) == 3
    seen = s.Carrier.receive(s.lexicon(), files["alphabet.eqg"])
    assert seen.ink.cells == tuple(i.original.anonymous() for i in leaf.items)
    # Separators or an action number are never included in a quoted image.
    for i, cell in enumerate(seen.ink.cells, 1):
        assert Image.open(BytesIO(files[f"originals/{i}.png"])).tobytes() == cell.rgba
        assert board.table.receive(cell) == i
        assert board.table.receive(cell) == leaf.arrange("shift").table.receive(cell)
        assert board.table.receive(cell) != leaf.arrange("rotate").table.receive(cell)
    assert not any("label" in x for x in row["items"])
    json.dumps(row)


def test_closed():
    for i in range(64):
        six = choose.inputs(i)
        assert len(six) == 8
        assert all(set(q) == {"kind", "language", "prompt", "question"} for q in six)
        assert [q["kind"] for q in six[::2]] == ["single", "pair", "triple", "mixed"]


def test_disjoint_columns(caller, monkeypatch):
    fired = []

    def score(trunk, codes, h):
        values = h.new_zeros((len(h), 10))
        values[:, (3, 1, 0)[len(fired) // 2]] = 12
        return values

    monkeypatch.setattr(s.library, "score", score)
    page = fixture().arrange()
    update = network.Update(caller.trunk, blocks=1, rank=4)
    result = s.write(
        caller,
        update,
        None,
        page,
        ["this", "that"],
        before_feedback=lambda i, j, mark: fired.append((i, j, mark)),
    )
    assert not update.in_use and len(fired) == 6
    for q, r in result:
        assert r.actions == (3, 1, 0)
        info, files = s.reply_files(page, q, r)
        assert [x["position"] for x in info["quoted"]] == [3, 1]
        assert files["quoted/2.png"] == s.png(fixture().items[0].original.original())
        json.dumps(info)
