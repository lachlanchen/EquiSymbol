"""Recover both planes of every published mixed paragraph answer. No inference."""

from io import BytesIO
from pathlib import Path
from PIL import Image

from equisymbol.paired_stream import PairedStrip
from equisymbol.visual_dialogue.print_run import proof
from radial.stream_folio import png
from research.visual_dialogue import common as c

HOME = c.BASE / "mixed-quotes"
READ = HOME / "examples"
OUT = HOME / "recovered"
SAMPLE = "e3066dfacba79f312176a507b95cbe276527dda882a30fa157cce987f6df2f9f"


def sheet(folio):
    picture, boxes = proof(folio, margin=0)
    data = png(picture)
    with Image.open(BytesIO(data)) as original:
        raw = original.convert("RGBA")
        for rect, glyph in zip(boxes, folio.cells, strict=True):
            assert raw.crop(rect).tobytes() == glyph.rgba
    return data


def recover():
    app = c.read(HOME / "application.json", SAMPLE)
    assert app["verified"] and app["check"] == c.digest(
        (HOME / "check.json").read_bytes()
    )
    rows = []
    images = {}
    for n, r in enumerate(app["notices"]):
        name = r["name"]
        assert name == ("en", "zh")[n // 4] + "-" + str((n // 2) % 2) + "-" + str(n % 2)

        def strip(key):
            file = name + "-" + key + ".eqr"
            h = app["assets"][file]
            assert h == r["page" if key == "source" else key]
            data = c.check(READ / file, h).read_bytes()
            packet = PairedStrip.loads(data)
            assert packet.eqr == data
            return packet

        source = strip("source")
        question = strip("question")
        answer = strip("answer")
        quote = strip("citation")
        assert (
            source.select(*r["bound"]) == quote
            and answer.original == answer.reading == quote.reading
        )
        pic = name.rsplit("-", 1)[0] + ".png"
        ph = app["assets"][pic]
        picture = c.check(READ / pic, ph)
        if r["route"] == "select":
            assert len(answer) == 1 and answer == quote
            with Image.open(picture) as im:
                assert (
                    im.convert("RGBA").crop(r["wanted"]).tobytes()
                    == answer.original.cells[0].rgba
                )
        fields = {}
        for k, s in (
            ("answer", answer.reading),
            ("crop", quote.original),
            ("question", question.reading),
        ):
            file = name + "-" + k + ".png"
            raw = images[file] = sheet(s)
            fields[k] = c.digest(raw)
        rows.append(
            dict(ordinal=n, name=name, glyphs=len(answer), source=ph, images=fields)
        )
    assert len(rows) == 8
    info = {
        "verified": True,
        "trial": SAMPLE,
        "rows": rows,
        "bindings": c.pins(
            [
                Path(__file__).relative_to(Path.cwd()),
                Path("equisymbol/visual_dialogue/print_run.py"),
                Path("equisymbol/paired_stream.py"),
                Path("radial/stream_folio.py"),
            ]
        ),
    }
    OUT.mkdir(exist_ok=True)
    for file, raw in images.items():
        p = OUT / file
        if not p.exists():
            c.install(p, lambda f: f.write(raw))
        assert raw == p.read_bytes()
    dst = HOME / "recovered.json"
    if dst.is_file():
        assert c.read(dst, c.digest(dst.read_bytes())) == info
    else:
        c.save(dst, info)
    print(c.digest(dst.read_bytes()), len(images), "verified images")


if __name__ == "__main__":
    recover()
