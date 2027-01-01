"""Release the two authored prints and the complete correspondence of returned marks."""

from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from equisymbol.paired_stream import PairedStrip
from tools.read_glyphs import Reader

from . import browser, site, study as s
from .study import c


def main(pin):
    t, b = s.begin(
        "specimens",
        s.R / "specimens.py",
        s.R / "browser.py",
        s.R / "site.py",
        "tools/read_glyphs.py",
        s.E / "local.cjs",
        c.check(s.path("python"), pin),
    )
    checked = s.read("python", pin)
    app = s.read("site", checked["site"])
    trials = s.read("browser", checked["browser"])
    model = s.read("export", app["export"])
    demo = {
        x["example"]: x
        for x in trials["viewports"]["desktop"]["rows"]
        if x.get("example")
    }
    pictures = site.examples()
    assert c.digest(site.archive(pictures)) == app["files"][site.NOTES]
    assert all(
        c.check(s.A / "examples" / k, v) for k, v in trials["example_files"].items()
    )
    out = {}
    cases = []
    with TemporaryDirectory(dir=s.W) as work, ZipFile(s.file(app, site.NOTES)) as z:
        local = Path(work)
        os.link(s.file(model, "open-reader.eqm"), local / app["spec"]["file"])
        with Reader(model_dir=local) as engine:
            for lang, photos in pictures.items():
                for k, data in photos.items():
                    name = lang + "-" + k + ".png"
                    assert z.read(name) == data
                    out[name] = data
                page = Image.open(BytesIO(photos["page"])).convert("RGBA")
                for example, query in [
                    (lang, Image.open(BytesIO(photos["question"]))),
                    (lang + "-changed", browser.OTHER[lang]),
                ]:
                    rec = engine.read(page, query)
                    reference = demo[example]
                    assert (
                        rec.text == reference["actual"]
                        and c.digest(rec.eqr) == reference["packet"]
                    )
                    assert rec.record["bounds"] == [
                        reference["start"],
                        reference["stop"],
                    ]
                    cells = PairedStrip.loads(rec.eqr).original.cells
                    for glyph, box in zip(cells, rec.record["cuts"], strict=True):
                        crop = page.crop(tuple(box[:4]))
                        assert (
                            crop.size == (glyph.width, glyph.height)
                            and crop.tobytes() == glyph.rgba
                        )
                    if example != lang:
                        out[example + ".eqr"] = rec.eqr
                        for key, layer in [
                            ("source", rec.original),
                            ("view", rec.proposed),
                        ]:
                            data = BytesIO()
                            layer.picture.save(data, format="PNG")
                            out[example + "-" + key + ".png"] = data.getvalue()
                    source, question = site.PRINTS[lang]
                    cases.append(
                        dict(
                            example=example,
                            source=source,
                            question=question if example == lang else query,
                            delivery="image" if example == lang else "text",
                            answer=rec.text,
                            bounds=rec.record["bounds"],
                            cells=len(cells),
                            crop=rec.record["cuts"],
                            eqr=c.digest(rec.eqr),
                        )
                    )
    folder = s.A / "examples"
    files = {
        name: c.install(folder / name, lambda f: f.write(data))
        for name, data in out.items()
    }
    s.finish(
        "specimens",
        t,
        b,
        python=pin,
        browser=checked["browser"],
        site=checked["site"],
        examples=cases,
        files=files,
        cells=sum(x["cells"] for x in cases),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
