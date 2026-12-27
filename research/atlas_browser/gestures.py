"""Operate the published controls. Decode every visible drawing from the actual downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from PIL import Image
import sys
from . import study as a
from .study import c, local, s
from equisymbol.visual_dialogue import reading, ink
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon

PUBLIC = a.A / "screens"


def download(tab, trigger, path):
    with tab.expect_download(timeout=15000) as action:
        tab.locator("#" + trigger).click()
    action.value.save_as(path)
    return Path(path).read_bytes()


def capture(tab, label, *, take=True):
    if take:
        tab.evaluate("window.scrollTo(0,0)")
        raw = tab.screenshot(full_page=True)
        shot = c.install(PUBLIC / (label + ".png"), lambda f: f.write(raw))
    else:
        shot = None
    with TemporaryDirectory(dir=a.W) as tmp:
        root = Path(tmp)
        meta = tab.evaluate("""() => {
          const id=s=>document.querySelector(s);
          return {message:id('#message').textContent, subject:id('#subject').textContent,
            caption:id('#caption').textContent, question:id('#text').hidden?null:id('#text').value,
            links:Array.from(document.querySelectorAll('#marks a'),a=>a.href),
            originals:Array.from(document.querySelectorAll('.plate canvas'),el=>
              Array.from(el.getContext("2d").getImageData(0,0,el.width,el.height).data))};
        }""")
        assert tab.locator("#downloadQuestion").is_visible(), meta["message"]
        raw = download(tab, "downloadQuestion", root / "q.png")
        p = ink.photo(raw)
        g = c.digest(p.tobytes())
        record = dict(key=label, screen=shot, source=g)
        cells = meta.pop("originals")
        digests = []
        if cells:
            packet = download(tab, "saveStream", root / "o.eqg")
            png = download(tab, "savePng", root / "o.png")
            assert all(
                u.startswith("https://commons.wikimedia.org/wiki/File:")
                for u in meta["links"]
            )
            recovered = reading.opaque(packet)
            with Image.open(BytesIO(png)) as image:
                assert image.size == (128 * len(cells), 128)
                for i, (cell, pixels) in enumerate(
                    zip(recovered.cells, cells, strict=True)
                ):
                    assert cell.rgba == bytes(pixels)
                    assert cell.original().size == (128, 128)
                    assert (
                        image.crop((128 * i, 0, 128 * (i + 1), 128))
                        .convert("RGBA")
                        .tobytes()
                        == cell.rgba
                    )
                    digests.append(cell.digest)
            record["packet"] = c.install(
                PUBLIC / (label + ".eqg"), lambda f: f.write(packet)
            )
            record["png"] = c.install(
                PUBLIC / (label + "-reply.png"), lambda f: f.write(png)
            )
        else:
            assert tab.locator("#exports").is_hidden()
        return dict(**record, **meta, digests=digests), raw


def visible(m):
    return [
        m[k] for k in ("source", "caption", "digests", "links", "subject", "message")
    ]


def main(pin):
    t, b = a.begin(
        "gestures", a.R / "gestures.py", a.path("result"), "equisymbol/visible_reply.py"
    )
    result = a.read("result", pin)
    verified = a.read("issued", result["issued"])
    release = a.read("build", verified["build"])
    book = s.atlas.Atlas()
    turns = []
    for lang, width, height in (("zh", 1350, 963), ("en", 390, 844)):
        with local.open_site(width=width, height=height, lang=lang) as (tab, seen):
            count = len(seen)
            v = local.received(tab)
            tab.context.set_offline(True)

            def step():
                nonlocal v
                v = local.received(tab, v)

            seed, picture = capture(tab, lang + "-first")
            assert seed["question"]
            assert (
                ink.snapshot(seed["question"]).tobytes() == ink.photo(picture).tobytes()
            )
            turns.append(seed)
            cells = ink.typeset(seed["question"])
            raw = Carrier.make(lexicon(), cells).payload
            for ext, payload in (("png", picture), ("eqg", raw)):
                tab.locator("#file").set_input_files(
                    dict(
                        name="question." + ext,
                        mimeType="image/png"
                        if ext == "png"
                        else "application/octet-stream",
                        buffer=payload,
                    )
                )
                tab.locator("#read").click()
                step()
                another, _ = capture(tab, lang + "-" + ext, take=ext == "png")
                turns.append(another)
                assert visible(seed) == visible(another)
                tab.locator("#remove").click()
            for k in (1, 2, 3):
                tab.locator(f"[data-example='{k}']").click()
                step()
                turns.append(capture(tab, lang + f"-{k}", take=k == 1)[0])
            tab.locator("#text").fill(
                "请给出馬的金文和隶书。"
                if lang == "zh"
                else "For 馬, show the bronze and clerical script forms."
            )
            tab.locator("#read").click()
            step()
            turns.append(capture(tab, lang + "-missing")[0])
            tab.locator("#language").click()
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert len(seen) == count
    for x in turns:
        if x["digests"]:
            page = book.lookup(x["subject"])
            assert page
            table = s.prior.table(book, x["subject"])
            assert all(any(r.ink.digest == h for r in table.rows) for h in x["digests"])
    a.finish(
        "gestures",
        t,
        b,
        result=pin,
        fit=release["fit"],
        outputs=turns,
        versions=2,
        after_start=0,
        independent_streams=sum(bool(r["digests"]) for r in turns),
        cells=sum(len(r["digests"]) for r in turns),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
