import pymupdf as fitz
from equisymbol import visible_pdf as d


def art(edit):
    with fitz.open() as f:
        p = f.new_page(width=480, height=250)
        edit(p)
        return f.tobytes()


def test_blank_and_invisible():
    for edit in [
        lambda p: None,
        lambda p: p.insert_text((20, 90), "never", render_mode=3),
        lambda p: p.insert_text((20, 90), "white", color=(1, 1, 1)),
    ]:
        out = d.read(art(edit))
        assert not out.text and not out.marks

    def cover(p):
        p.insert_text((20, 90), "old")
        p.draw_rect(fitz.Rect(15, 65, 110, 115), color=None, fill=(0.2, 0.5, 0.3))
        p.insert_text((20, 140), "actual")

    assert d.read(art(cover)).text == "actual"


def test_change_owner():
    def same(p):
        p.insert_text((20, 90), "A")
        p.insert_text((20, 90), "A")

    def conflict(p):
        p.insert_text((20, 90), "0")
        p.insert_text((20, 90), "3")

    yes = d.read(art(same))
    no = d.read(art(conflict))
    assert yes.text == "A" and len(yes.marks) == 1 and yes.counts["overprint"] == 1
    assert not no.text

    def different(p):
        p.insert_text((20, 90), "3", render_mode=3)
        p.insert_text((20, 90), "0")

    b = d.read(art(different))
    assert b.text == "0"


def test_original_pixels_order_and_separation():
    def draw(p):
        for x, y, t in [
            (230, 90, "45.00"),
            (180, 45, "2017"),
            (25, 90, "Service"),
            (120, 90, "1,220.75"),
        ]:
            p.insert_text((x, y), t, fontsize=14)

    src = art(draw)
    p = d.read(src)
    with fitz.open(stream=src, filetype="pdf") as doc:
        assert d.pixels(d.render(doc)) == p.png()
    assert p.text == "2017\nService   1,220.75   45.00"
    assert set(p.digits()) == {"2017", "4883/4", "45"}
    for original, cell in zip(p.marks, p.stream().cells, strict=True):
        assert original.box == cell.box and original.changed >= 2
        assert cell.rgba == p.image.crop(original.box).convert("RGBA").tobytes()
        assert cell.text is cell.suggested is None
        assert p.text[original.start : original.end] == original.reading
