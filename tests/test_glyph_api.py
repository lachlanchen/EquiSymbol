"""Inspect and pass real mark streams without loading any reader weights."""

from pathlib import Path
import json
import pytest
from equisymbol import glyphs as g
from equisymbol.day import workbook as w
from radial.stream_folio import Folio, Glyph


def known():
    path = (
        Path(__file__).resolve().parents[1]
        / "evidence/stream-v1/marked-evidence/example/001/question.eqg"
    )
    return g.Carrier.receive(g.lexicon(), path.read_bytes()).ink


def specimen(unnamed=False, decline=False):
    f = known()
    shape = Glyph(5, 7, b"\xaf\x12\x32\xff" * 35)
    a = Folio((shape, *f.cells[:1])) if unnamed else Folio(f.cells[:3])
    c = w.Record()
    c.add("page", a)
    c.add("question", f)
    if not decline:
        c.add("answer", a)
    return dict(
        reader="cited",
        native=True,
        release=w.READERS["cited"]["pin"],
        action="declined" if decline else "quote",
        locations=[] if decline else [dict(kind="quote", start=0, stop=len(a))],
        strips=c.strips,
        blobs=c.blobs,
    )


@pytest.mark.parametrize("missing", [False, True])
def test_save_select_and_pass(missing, tmp_path):
    r = g.Reading._receive(specimen(unnamed=missing))
    assert r.answer.ink == r.page.ink
    clip = r.answer.select(0, 1)
    assert clip.ink.cells == r.answer.ink.cells[:1]
    assert (clip.text is None) == missing
    with pytest.raises(ValueError):
        r.answer.select(1, 1)
    target = r.save(tmp_path / "sample")
    with pytest.raises(FileExistsError):
        r.save(target)
    meta = json.loads((target / "record.json").read_text())
    for name, h in meta["files"].items():
        assert g.digest((target / name).read_bytes()) == h
    assert (target / "answer.eqg").read_bytes() == r.answer.eqg
    assert (target / "answer.txt").exists() == (not missing)
    assert (target / "answer.ids.json").exists() == (not missing)
    for x in (r.answer, r.answer.eqg, r.answer.ink, target / "answer.eqg"):
        assert w.field(g._input(x)) == r.answer.eqg
    ids = r.strips["question"].ids
    assert ids and w.field(g._input(ids)) == w.field(
        g._input(target / "question.ids.json")
    ) == list(ids)


def test_decline_has_no_files(tmp_path):
    r = g.Reading._receive(specimen(decline=True))
    assert r.answer is None
    path = r.save(tmp_path / "record")
    assert not list(path.glob("answer*"))
    assert (path / "page.eqg").exists()


def test_digest_label_selection_and_header(tmp_path):
    for corrupt in ("blob", "labels", "region", "ids", "empty", "sizes"):
        d = specimen()
        a = d["strips"]["answer"]
        if corrupt == "blob":
            d["blobs"][a["packet"]] = "YWJj"
        if corrupt == "labels":
            a["text"] = None
        if corrupt == "region":
            d["locations"][0]["start"] = 1
        if corrupt == "ids":
            a["addresses"] = []
        if corrupt == "empty":
            d["action"] = "declined"
        if corrupt == "sizes":
            a["marks"] = 1
        with pytest.raises(ArithmeticError):
            g.Reading._receive(d)
    p = tmp_path / "clip.eqg"
    p.write_bytes(b"wrong")
    for x in (p, [True], [1.5], [None], [-1], [], b""):
        with pytest.raises(ValueError):
            g._input(x)


def test_paths_do_not_turn_string_prompts_into_files(tmp_path):
    a = tmp_path / "paper.txt"
    a.write_text("Vocabulary\n")
    assert w.field(g._input(a)) == "Vocabulary"
    assert w.field(g._input(str(a))) == str(a)
    with pytest.raises(ValueError):
        g.Reader("invalid")


def test_pdf_raster_uses_no_words(tmp_path, monkeypatch):
    import pymupdf
    from PIL import Image
    from io import BytesIO

    def make(file, latent):
        with pymupdf.open() as pdf:
            pdf.new_page(width=250, height=120)
            p = pdf.new_page(width=240, height=152)
            p.insert_text((20, 50), "This line is printed.")
            p.insert_text((20, 96), latent, render_mode=3)
            pdf.save(file)

    a, b = tmp_path / "capture.pdf", tmp_path / "other.pdf"
    make(a, "A name in the layer")
    make(b, "A different name")

    def fail(*args, **kwargs):
        raise AssertionError("Text extraction invoked")

    monkeypatch.setattr(pymupdf.Page, "get_text", fail)
    raw, meta = g.PDFPage(a, 2).raster()
    other, note = g.PDFPage(b, 2).raster()
    assert (
        raw == other and meta["pdf"] != note["pdf"] and meta["raster"] == g.digest(raw)
    )
    assert meta["number"] == meta["pages"] == 2
    with Image.open(BytesIO(raw)) as image:
        assert image.size == (480, 304) and image.convert("L").getextrema() == (0, 255)
    for n in (False, 0, 3, -1):
        with pytest.raises(ValueError):
            g.PDFPage(a, n).raster()


def test_genuine_decline_kept_separate(monkeypatch, tmp_path):
    from equisymbol.day import workbook_models
    from equisymbol.shared_turns import UNKNOWN

    d = specimen()
    d.update(reader="mixed", action="declined", locations=[])
    h = d["strips"]["answer"]["packet"]
    monkeypatch.setitem(w.READERS, "mixed", {"pin": d["release"]})
    table = {"bank": {UNKNOWN: h}}
    monkeypatch.setattr(workbook_models, "TRANSFER", table, raising=False)
    result = g.Reading._receive(d)
    assert result.answer is None and g.digest(result.emission.eqg) == h
    out = result.save(tmp_path / "result")
    assert (
        not any(out.glob("answer*"))
        and g.digest((out / "decline.eqg").read_bytes()) == h
    )
    table["bank"][UNKNOWN] = "0" * 64
    with pytest.raises(ArithmeticError):
        g.Reading._receive(d)
