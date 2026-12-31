from io import BytesIO
import runpy
from pathlib import Path
from zlib import crc32

from PIL import Image
import pytest

from radial.stream_folio import Folio, Glyph, PAPER, png
from equisymbol import paragraph_png as p


def sample():
    art = Image.new("RGBA", (23, 29), PAPER)
    art.putpixel((9, 17), (34, 17, 205, 0))
    art.putpixel((13, 1), (155, 16, 28, 255))
    art.putpixel((15, 27), (2, 39, 215, 128))
    a = Glyph.from_image(art, text="X", suggested="A")
    b = Glyph.from_image(Image.new("RGBA", (29, 29), PAPER), text=" ")
    return Folio((a, b, a, b, a, a, a, b, a, a) * 9)


@pytest.mark.parametrize("cols", p.CHOICES)
def test_anonymous_marks_and_blank_columns(cols):
    run = sample()
    raw = p.dump(run, cols)
    assert p.indexed(raw)
    assert raw == p.dump(run.strip_labels(), cols)
    assert p.load(raw).fingerprint == run.fingerprint
    assert all(c.text is None and c.suggested is None for c in p.load(raw).cells)
    assert len(p._geometry(raw)) == p.INDEX.size + 12 * len(run)
    with Image.open(BytesIO(raw)) as photo:
        assert photo.mode == "RGBA"
        assert photo.width <= 32 * cols and photo.height > 45
        assert not p.indexed(png(photo))
        assert photo.tobytes().count(bytes((34, 17, 205, 0))) == 63
    with pytest.raises(ValueError):
        p.load(raw, limit=len(run) - 1)


def changed(data, index):
    offset = 33
    return (
        data[:offset]
        + p.CHUNK.pack(len(index), p.KEY)
        + index
        + p.CRC.pack(crc32(p.KEY + index))
        + data[offset + 12 + len(p._geometry(data)) :]
    )


def test_reject_even_valid_crc_if_order_or_page_changed():
    raw = p.dump(sample())
    index = p._geometry(raw)
    header = index[: p.INDEX.size]
    cuts = list(p.CUT.iter_unpack(index[len(header) :]))
    other = p.dump(Folio((sample().cells[1],) * 90))
    # Give the other pixels the original cut list, preserving all CRCs.
    with pytest.raises(ValueError):
        p.load(changed(other, index))
    # Interchanging two occurrences of one glyph keeps the stream digest.
    # The canonical geometry still has to match in every position.
    cuts[0], cuts[2] = cuts[2], cuts[0]
    with pytest.raises(ValueError, match="geometry"):
        p.load(changed(raw, header + b"".join(p.CUT.pack(*c) for c in cuts)))
    with Image.open(BytesIO(raw)) as im:
        im.load()
        im.putpixel((0, 0), (0, 0, 0, 255))
        spoof = png(im)
        spoof = spoof[:33] + raw[33 : 45 + len(index)] + spoof[33:]
        with pytest.raises(ValueError, match="geometry"):
            p.load(spoof)
    for v in [
        raw[:-8],
        raw + b"!",
        raw[:42] + bytes([raw[42] ^ 1]) + raw[43:],
        changed(raw, index[:-1]),
        changed(raw, index * 2),
        raw[:33] + raw[33 : 45 + len(index)] + raw[33:],
    ]:
        with pytest.raises(ValueError):
            p.load(v)


def test_ordinary_images_keep_ordinary_path_and_no_resizing():
    from equisymbol.day import paragraphs as d

    blob = png(sample().cells[0].original())
    page = dict(kind="pixels", data=d.w.encode(blob))
    r = dict(page=page, question={"kind": "text", "data": "hello"})
    assert d.reopen(r) == (r, {})
    with pytest.raises(ValueError):
        p.dump(sample(), columns=0)
    with pytest.raises(ValueError):
        p.dump(Folio((Glyph.from_image(Image.new("L", (430, 20), 5)),)))
    with pytest.raises(ValueError):
        p.load(blob)
    with pytest.raises(d.BadInput):
        d.reopen(dict(page=dict(kind="pixels", data=d.w.encode(p.dump(sample())[:-8]))))


def test_integrated_host_and_optional_course():
    from equisymbol.day import paragraphs as d

    desk = d.Desk(course=None)
    record = desk.about()["lens"]
    assert record["default"] == "unified" and "linked" in record["readers"]
    assert "quotation" not in record["readers"]
    with pytest.raises(d.BadInput):
        desk.answer({"mode": "lens", "reader": "quotation"})
    assert "paragraph.show(r,img)" in d.typeset(d.questions.assets()[0])
    assert d.application(desk, 8269)
    assert desk.engine is None


def test_menu_keeps_actions_and_protects_other_entries(tmp_path):
    app = runpy.run_path("tools/ilm-menu")
    folder = tmp_path / "menu"
    root = Path.cwd()
    desktop = folder / "equisymbol-glyphs.desktop"
    app["install"](folder, root, glyphs=True, follow=True)
    app["install"](folder, root, glyphs=True, paragraphs=True)
    text = desktop.read_text()
    assert 'ilm-menu" --open\n' in text and 'ilm-menu" --open --start linked' in text
    app["install"](folder, root, glyphs=True)
    assert desktop.read_text() == text
    desktop.write_text(text + "# Customized.")
    with pytest.raises(FileExistsError):
        app["install"](folder, root, glyphs=True, paragraphs=True)
