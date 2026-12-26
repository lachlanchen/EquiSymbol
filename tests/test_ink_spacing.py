from dataclasses import replace
from itertools import product
from random import Random

from PIL import Image
import pytest
from equisymbol.visual_dialogue import ink, ink_spacing as s
from radial.stream_folio import Folio, Glyph, PAPER


def stroke(w=32, h=32, x=4, colour=(0, 0, 0, 255)):
    img = Image.new("RGBA", (w, h), PAPER)
    if x is not None:
        img.putpixel((x, h // 2), colour)
    return Glyph.from_image(img)


@pytest.mark.parametrize("close", [False, True])
def test_alpha_blank_and_hard_wrap(close):
    r = Folio(
        (
            stroke(),
            stroke(7, 32, 1, (1, 2, 3, 0)),
            stroke(7, 1, 3, (255, 255, 255, 0)),
            stroke(x=None),
            stroke(1, 4, 0),
            ink.LINE,
            stroke(191, 138, 177),
        )
    )
    sheet, layout = s.display(r, close=close)
    assert s.checked(sheet, layout) == r
    assert s.recover(sheet, layout["cells"]) == r
    cells = layout["cells"]
    assert cells[-1][1] >= cells[-2][3]
    if close:
        assert [x[2] - x[0] for x in cells][:5] == [1, 1, 1, 6, 1]
    assert sheet.size[0] * sheet.size[1] == 1024 * layout["positions"]
    assert layout["positions"] >= 64
    decorated = Folio(
        tuple(replace(c, text="N", confidence=0.99, method="estimate") for c in r.cells)
    )
    assert layout == s.display(decorated, close=close)[1]


def test_width_large_outside_standard():
    sheet, layout = s.display(Folio((stroke(950, 95, 725),)), close=False)
    assert sheet.width == 992
    assert s.checked(sheet, layout).cells[0].width == 950


def test_empty():
    raw = Folio(())
    page, record = s.display(raw)
    assert s.checked(page, record) == raw
    assert record["positions"] == 64


def test_edges_and_corruption():
    base = stroke().original()
    base.putpixel((0, 31), (255, 255, 255, 254))
    base.putpixel((31, 3), (254, 255, 255, 255))
    run = Folio((Glyph.from_image(base),))
    image, rec = s.display(run)
    assert rec["cells"][0][-2:] == [0, 0]
    assert s.checked(image, rec) == run
    with pytest.raises(ValueError):
        s.checked(image, dict(rec, positions=12))
    for row in [
        [0, 0, 1, False, 1, 0],
        [-1, 0, 1, 2, 0, 1],
        [0, 0, 1, 1, 0, 9999999],
        [0, 0, 1, 1, -1, 0],
        [1, 2],
    ]:
        with pytest.raises(ValueError):
            s.recover(image, [row])
    image.putpixel((0, 0), (1, 2, 3, 4))
    with pytest.raises(ValueError):
        s.checked(image, rec)


def full(forms, cols, gap):
    n = len(forms)
    width = 32 * (cols - 1)
    for mask in product((True, False), repeat=n - 1):
        cuts = [0] + [i + 1 for i, take in enumerate(mask) if take] + [n]
        height = splits = rag = 0
        for i, j in zip(cuts, cuts[1:]):
            if any(v.hard for v in forms[i : j - 1]):
                break
            used = sum(m.width for m in forms[i:j]) + gap * (j - i - 1)
            if used > width:
                break
            height += max(m.rows for m in forms[i:j])
            if j < n and not forms[j - 1].hard:
                rag += (width - used) ** 2
                splits += forms[j - 1].narrow and forms[j].narrow
        else:
            yield height, splits, rag, tuple(-c for c in cuts[-2:0:-1])


def test_all_partitions_variable_heights():
    r = Random(1200481)
    for _ in range(120):
        forms = [
            s.Shape(
                0,
                r.randint(1, 240),
                r.randint(1, 6),
                r.choice([False, True]),
                r.random() < 0.1,
            )
            for _ in range(r.randint(2, 10))
        ]
        for gap in (0, 2):
            cols = r.randint(8, 15)
            gold = min(full(forms, cols, gap), default=None)
            plan = s.layout(forms, cols, gap)
            if gold is None:
                assert plan is None
            else:
                assert (
                    plan["height"],
                    plan["breaks"],
                    plan["slack"],
                    tuple(-c for c in plan["ends"][-2::-1]),
                ) == gold
                assert plan["potential"][-1] == gold[0]
                assert plan["positions"] == cols * max(gold[0] + 1, 3, -(-64 // cols))


def test_canonical_mixed_file(tmp_path):
    from equisymbol import space_glyphs as app
    from equisymbol.visual_dialogue import reading

    run = Folio(
        (
            *reading.spelled("the day 水").cells,
            stroke(81, 54, 80, (14, 177, 193, 0)),
            ink.LINE,
        )
    )
    data = app.Carrier.make(app.lexicon(), run).payload
    f = tmp_path / "query.eqg"
    f.write_bytes(data)
    folder = tmp_path / "sheet"
    app.main(["--glyphs", str(f), "--out", str(folder)])
    out = tmp_path / "recovered.eqg"
    app.main(["--sheet", str(folder), "--out", str(out)])
    assert out.read_bytes() == data
    with pytest.raises(FileExistsError):
        app.main(["--sheet", str(folder), "--out", str(out)])


def test_ordinary_words_in_paragraph_layout():
    a = stroke()
    space = stroke(x=None)
    run = Folio(((a,) * 15 + (space,)) * 24)
    p, cut = s.display(run, paragraph=True)
    assert s.checked(p, cut) == run
    assert p.width == 704
    assert all(i % 16 == 0 for i in cut["alternatives"][0]["ends"])
    assert cut["alternatives"][0]["potential"] is None
    with pytest.raises(ValueError):
        s.display(run, close=False, paragraph=True)
