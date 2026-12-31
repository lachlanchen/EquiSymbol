"""Collect original photographs, print the screens and seal every request."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pyarrow.parquet as pq
from fontTools.ttLib import TTFont
from PIL import Image, ImageOps
from playwright.sync_api import sync_playwright

from research.stream_camera import render
from research.observed_pages import study as op, source
from research.observed_pages.reserve import group
from research.one_field import pictures as material
from research.ink_choice import study as fitted
from equisymbol.document_eye import pages
from . import study as s, screen
from .study import c

FACES = {
    "en": (
        "Noto Sans",
        "truetype/noto/NotoSans-Regular.ttf",
        0,
        "89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d",
    ),
    "zh": (
        "Noto Sans CJK SC",
        "opentype/noto/NotoSansCJK-Regular.ttc",
        2,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    ),
}


def fonts():
    codes = {}
    for key, (_, leaf, n, pin) in FACES.items():
        path = c.check(Path("/usr/share/fonts") / leaf, pin)
        with TTFont(path, fontNumber=n) as f:
            codes[key] = set(f.getBestCmap())
    return codes


def training():
    """Recheck actual original RGB after the stock orientation and alpha transform."""
    previous = c.read(material.OUT, fitted.LAYOUT)
    roster = list(material.load_rows(material.INDEX, previous["rows"]))
    imgs = set()
    cells = set()
    original = previous["bindings"]
    for k, stream in enumerate(
        (material.printed(original["print"]), material.documents(original["document"]))
    ):
        for j, (metadata, raw) in enumerate(stream):
            i = k * material.N + j
            assert roster[i]["image"] == metadata["image"] == c.digest(raw)
            imgs.add(metadata["image"])
            cells.add(pages.identity(pages.photo(raw)))
        assert j == material.N - 1
        print("image check", k, j + 1, flush=True)
    assert len(roster) == 4096
    return imgs, cells


def embedded(k):
    from base64 import b64encode

    _, leaf, face, checksum = FACES[k]
    path = c.check(Path("/usr/share/fonts") / leaf, checksum)
    if path.suffix == ".ttf":
        data = path.read_bytes()
    else:
        # Chromium cannot select a member by its family name in an
        # offline collection. Extract that member with all its outlines.
        with TTFont(path, fontNumber=face, recalcTimestamp=False) as font:
            blob = BytesIO()
            font.save(blob)
            data = blob.getvalue()
    flavor = "ttf" if path.suffix == ".ttf" else "otf"
    return "data:font/" + flavor + ";base64," + b64encode(data).decode("ascii")


def room(browser, k, dark):
    page = browser.new_page(
        viewport=dict(width=716, height=720),
        device_scale_factor=1,
        locale="zh-CN" if k == "zh" else "en-US",
        timezone_id="UTC",
        offline=True,
    )
    ink, paper = ("black", "white") if dark else ("white", "black")
    page.set_content(f"""<!doctype html><meta charset=utf-8>
    <style>@font-face {{font-family:Study;src:url('{embedded(k)}')}}
    *{{margin:0;padding:0;box-sizing:border-box}}
    body{{background:{paper}}}
    main{{font:400 20px/30px Study,sans-serif;color:{ink};background:{paper};
    padding:18px;width:100%;white-space:pre-wrap;overflow-wrap:anywhere;hyphens:none}}</style>
    <main lang={k}></main>""")
    assert page.evaluate("""async()=>{const list=await document.fonts.load("20px Study");
    await document.fonts.ready;return list.length===1 && list[0].status==="loaded"}""")
    return page


def printed(pg, text, codes):
    if any(not x.isspace() and ord(x) not in codes for x in text):
        return None
    raw, layout, err = render.capture(pg, text)
    if err:
        return None
    pic = pages.photo(raw)
    if (
        pic.width != 716
        or (pic.height - 36) % 30
        or pic.height <= 36
        or layout["scroll"] > 716
    ):
        return None
    pixels = np.asarray(pic)
    if np.all(pixels == pixels[0, 0]):
        return None
    if (pixels[:, :, 0] != pixels[:, :, 1]).any() or (
        pixels[:, :, 0] != pixels[:, :, 2]
    ).any():
        # Resolve browser subpixel antialiasing once, before either
        # polarity is shown. Preserve every pixel coordinate.
        pic = pic.convert("L").convert("RGB")
        standard = BytesIO()
        pic.save(standard, "PNG")
        raw = standard.getvalue()
    rev = BytesIO()
    ImageOps.invert(pic).save(rev, "PNG")
    return raw, rev.getvalue()


def output(archive, data):
    key = c.digest(data)
    if key not in archive.NameToInfo:
        archive.writestr(key, data)
    return key


def screens(archive, x, fit):
    take = []
    codes = fonts()
    keeping = Counter()
    miss = Counter()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(headless=True)
        version = browser.version
        try:
            printers = {
                (k, dark): room(browser, k, dark)
                for k in FACES
                for dark in (True, False)
            }
            for i, d in enumerate(x):
                k = d["key"]
                dark = keeping[k] % 2 == 0
                pg = printers[k[:2], dark]
                page = printed(pg, d["passage"], codes[k[:2]])
                ask = printed(pg, d["questions"][0], codes[k[:2]])
                if not page or not ask:
                    miss[k] += 1
                    continue
                if any(
                    c.digest(raw) in fit[0]
                    or pages.identity(pages.photo(raw)) in fit[1]
                    for raw in page
                ):
                    raise ValueError("Retained screen in training")
                assert bool(pages.photo(page[0]).getpixel((0, 0))[0] > 127) == dark
                a, b, q, u = (output(archive, raw) for raw in (*page, *ask))
                take.append(
                    dict(
                        group=k,
                        screen=True,
                        id=d["id"],
                        document=d["document"],
                        page=a,
                        q=q,
                        reverse=b,
                        rq=u,
                        dark_ink=dark,
                    )
                )
                keeping[k] += 1
                if (i + 1) % 48 == 0:
                    print("screens", i + 1, flush=True)
        finally:
            browser.close()
    return take, dict(browser=version, fonts=FACES, success=keeping, failed=miss)


def collect():
    by = {(k, "cognition VQA " + language): [] for k, language, n in op.KINDS}
    order = 0
    ids = set()
    for part, (f, n, h) in enumerate(source.members()):
        source.check(f, n, h)
        table = pq.ParquetFile(f)
        fields = ["id", "type", "dataset_name", "question", "image"]
        offset = 0
        for batch in table.iter_batches(
            batch_size=16, columns=fields, use_threads=False
        ):
            for r in batch.to_pylist():
                code = r["id"]
                assert code not in ids
                ids.add(code)
                if group(r) in by:
                    raw = r["image"]["bytes"]
                    key = c.digest(raw)
                    by[group(r)].append(
                        dict(
                            id=code,
                            raw=raw,
                            q=r["question"],
                            part=part,
                            offset=offset,
                            row=order,
                            source=key,
                            rank=op.rank(code, key),
                        )
                    )
                order += 1
                offset += 1
    assert order == 10000
    return by


def photos(archive, fit):
    existing = op.cases(c.read(op.path("reserve"), s.SCANS))
    assert len(existing) == 160
    old = {r["source"] for r in existing}
    seen = {r["picture"] for r in existing}
    for r in existing:
        assert pages.identity(pages.photo(op.img(r["source"]))) == r["picture"]
    groups = collect()
    counts = {}
    rows = []
    for name, language, wanted in op.KINDS:
        items = groups[name, "cognition VQA " + language]
        tally = Counter()
        for x in sorted(items, key=lambda a: (a["rank"], a["row"])):
            if x["source"] in old:
                tally["same_file"] += 1
                continue
            q = x.pop("q")
            if not q or not q.strip() or "\0" in q or len(q) > 8192:
                tally["question"] += 1
                continue
            data = x.pop("raw")
            try:
                im = pages.photo(data)
            except (OSError, ValueError, Image.DecompressionBombError):
                tally["decode"] += 1
                continue
            plane = pages.identity(im)
            if plane in seen:
                tally["same_plane"] += 1
                continue
            if tally["selected"] >= wanted:
                tally["overflow"] += 1
                continue
            old.add(x["source"])
            seen.add(plane)
            tally["selected"] += 1
            if plane in fit[1] or x["source"] in fit[0]:
                tally["training_exclusion"] += 1
                continue
            key = output(archive, data)
            assert key == x["source"]
            rows.append(
                dict(
                    x,
                    group=name,
                    dataset=name,
                    screen=False,
                    language=language,
                    q=q,
                    question=c.digest(q),
                    page=key,
                    picture=plane,
                )
            )
        assert sum(tally.values()) - tally["training_exclusion"] == len(items)
        counts[name] = tally
        print(name, dict(tally), flush=True)
    return rows, counts


def inputs(pin):
    pub = s.read("media", pin)
    rows = list(c.consume(s.WORK / s.ADDRESS, pub["addresses"]))
    assert len(rows) == len({r["page"] for r in rows}) == pub["units"]
    assert Counter(x["group"] for x in rows) == pub["groups"]
    digests = {
        r[k]
        for r in rows
        for k in (("page", "reverse", "q", "rq") if r["screen"] else ("page",))
    }
    with ZipFile(c.check(s.WORK / s.IMAGES, pub["pictures"])) as a:
        assert len(a.namelist()) == len(digests) and set(a.namelist()) == digests
        raw = {key: a.read(key) for key in digests}
    assert all(c.digest(data) == key for key, data in raw.items())
    for r in rows:
        if r["screen"]:
            for x, y in (("page", "reverse"), ("q", "rq")):
                assert (
                    ImageOps.invert(pages.photo(raw[r[x]])).tobytes()
                    == pages.photo(raw[r[y]]).tobytes()
                )
        else:
            assert (
                c.digest(r["q"]) == r["question"]
                and pages.identity(pages.photo(raw[r["page"]])) == r["picture"]
            )
    return rows, raw


def main(pin):
    t, b = s.next_stage(
        "media",
        "screen",
        pin,
        s.ROOT / "media.py",
        op.R / "source.py",
        op.R / "study.py",
        c.check(op.path("reserve"), s.SCANS),
        "research/stream_camera/render.py",
        "equisymbol/document_eye/pages.py",
        "research/one_field/pictures.py",
        c.check(material.OUT, fitted.LAYOUT),
        c.check(fitted.file("fit"), s.WEIGHTS),
    )
    doc = s.read("screen", pin)
    eligible = c.read(s.WORK / screen.PRIVATE, doc["evidence"])["take"]
    src = s.read("roster", doc["source"])
    x = [
        a
        for a, ok in zip(
            c.consume(s.WORK / s.WORDS, src["questions"]), eligible, strict=True
        )
        if ok
    ]
    assert Counter(a["key"] for a in x) == doc["admit"]
    fit = training()
    images = s.WORK / s.IMAGES
    with ZipFile(images, "x") as archive:
        other, coverage = photos(archive, fit)
        print_rows, info = screens(archive, x, fit)
    rows = print_rows + other
    assert len(rows) == len({r["page"] for r in rows})
    s.end(
        "media",
        t,
        b,
        clean=pin,
        training_images=len(fit[0]),
        training_planes=len(fit[1]),
        coverage=coverage,
        print=info,
        addresses=c.rows(s.WORK / s.ADDRESS, rows),
        pictures=c.sha(images),
        units=len(rows),
        groups=Counter(r["group"] for r in rows),
        requests=len(list(s.plan(rows))),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
