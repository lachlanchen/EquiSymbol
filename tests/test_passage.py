from PIL import Image
import pytest

from equisymbol import language, passage
from equisymbol.visual_dialogue import page_phase
from research.twin_print import draw
from radial.stream_folio import Glyph, Folio


@pytest.mark.parametrize("layout", passage.STYLES)
def test_published_layout(tmp_path, layout):
    page = "客船从广州开往北海。"
    question = "去哪里？"
    prepared = language.see(question)
    prepared.save(tmp_path / "q")
    inputs, raw, shown, r = passage._prepare(
        language, page, tmp_path / "q", layout, True
    )
    assert inputs["question"] == prepared
    expected = draw.page(page, question, layout)
    assert raw.tobytes() == expected.tobytes() and raw.size == expected.size
    assert r["layout"] == layout
    inverse = page_phase.Projection(**r["spacing"])
    assert inverse.recover(shown).tobytes() == raw.tobytes()
    stream = inputs["sheet"]
    stream.save(tmp_path / "sheet")
    for o in (raw, language.Source.open(tmp_path / "sheet")):
        _, p, v, rr = passage._prepare(language, o, None, layout, True)
        assert p.tobytes() == raw.tobytes() and v.tobytes() == shown.tobytes()
        assert rr["shown"] == r["shown"]
    assert passage._prepare(language, stream, None, layout, False)[3]["spacing"] is None


def test_raw_images_stay_in_place():
    top = Image.new("RGB", (324, 47), "white")
    top.paste("navy", (67, 3, 70, 44))
    bottom = Image.new("RGB", (129, 50), "white")
    bottom.paste("red", (32, 19, 94, 28))
    parts, r, v, m = passage._prepare(language, top, bottom, "fixed_cells", True)
    assert m["layout"] == "stacked"
    assert r.crop((0, 0, 324, 47)).tobytes() == top.tobytes()
    assert r.crop((0, 79, 129, 129)).tobytes() == bottom.tobytes()
    assert page_phase.Projection(**m["spacing"]).recover(v).tobytes() == r.tobytes()


def test_new_picture_needs_no_name():
    mark = Image.new("RGBA", (35, 35), "yellow")
    mark.paste("purple", (9, 6, 33, 18))
    f = Folio((Glyph.from_image(mark),))
    source = language.see(f)
    assert source.read().spelling() is None
    raw, style = passage._assemble(source, language.see("What color?"), "proportional")
    assert style == "stacked"
    assert raw.crop((0, 0, *source.image.size)).tobytes() == source.image.tobytes()


def test_bad_options_fail_before_inference(tmp_path):
    with pytest.raises(ValueError):
        passage.read(None, "none", arm="other")
    with pytest.raises(TypeError):
        passage._prepare(language, "none", None, "fixed_cells", 2)
    with pytest.raises(ValueError):
        passage._assemble(language.see("yes"), None, "other")
    with pytest.raises(SystemExit):
        passage.main(["--text", "test", "--out", str(tmp_path)])
    with pytest.raises(ValueError):
        passage._prepare(language, "", "Question", "fixed_cells", True)


def test_recount_refuses_drift():
    from research.passage import verify
    from research.passage.release import main

    assert callable(main)
    expected = dict.fromkeys(verify.CHECK, 0)
    assert verify.compare(expected, dict(expected)) == []
    for field in expected:
        assert verify.compare(dict(expected, **{field: 1}), expected) == [field]


def test_install_contains_print_path():
    from pathlib import Path
    from research.sightline.checkout import list_files

    files = list_files(Path("ilm-passage-files.txt").read_text())
    assert all(f.is_file() for f in files)
    assert set(list_files(Path("ilm-language-files.txt").read_text())) < set(files)
    assert Path("equisymbol/visual_dialogue/answer_extent.py") in files
    assert Path("research/twin_print/draw.py") in files
    assert Path("research/visual_dialogue/common.py") in files
