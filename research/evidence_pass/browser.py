"""Read through a selective decision on desktop and the saved offline page."""

from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol.open_reading import bundle
from equisymbol.paired_stream import PairedStrip
from research.open_reading import browser as app
from . import study as s, site, emit, sources
from .study import old, c


@contextmanager
def locally(staged, model):
    hits = Counter()
    pages = {
        "/read-evidence.html": (s.file(staged, site.APP), "text/html; charset=utf-8"),
        "/" + staged["spec"]["file"]: (
            old.file(model, bundle.MODEL),
            "application/octet-stream",
        ),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits[self.path] += 1
            if self.path not in pages:
                self.send_error(404)
                return
            p, mime = pages[self.path]
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", p.stat().st_size)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with p.open("rb") as f:
                for buf in iter(lambda: f.read(1 << 20), b""):
                    self.wfile.write(buf)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    owner = Thread(target=server.serve_forever, daemon=True)
    owner.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/read-evidence.html", hits
    finally:
        server.shutdown()
        owner.join()
        server.server_close()


def respond(pg):
    app.click(pg, "ask")
    pg.wait_for_function("""()=>{
      const e=id=>document.getElementById(id);
      return !e("ask").disabled && (!e("reading").hidden ||
        !e("decline").hidden || e("note").classList.contains("error"));
    }""")
    error = pg.locator("#note.error")
    if error.count():
        raise ValueError(error.inner_text())
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    return pg.locator("#decline").is_hidden()


def inspect(pg, available):
    if not available:
        assert pg.locator("#reading").is_hidden() and pg.locator("#pair").is_hidden()
        assert not pg.locator("#written").text_content()
        app.click(pg, "language")
        assert (
            pg.locator("#reading").is_hidden() and pg.locator("#tentative").is_visible()
        )
        app.click(pg, "language")
        app.click(pg, "tentative")
        assert pg.locator("#qual").is_visible()
    assert pg.locator("#decline").is_hidden()
    stat = json.loads(pg.locator("#stats").text_content())
    assert available is stat["offered"] is (stat["support"] >= stat["threshold"])
    wire = app.download(pg, "pair").path().read_bytes()
    pair = PairedStrip.loads(wire)
    assert len(pair) == stat["marks"]
    assert pair.original.fingerprint == stat["original_sha256"]
    assert pair.reading.fingerprint == stat["reading_sha256"]
    return stat, wire, pair


def specimens(pg, name, public):
    checks = []
    for lang in ("en", "zh"):
        app.click(pg, "example-" + lang)
        for key in ("p", "q"):
            pg.locator("#" + key + "-file img").wait_for(state="visible")
        item = name + "-" + lang
        for arm in ("original", "changed"):
            if arm == "changed":
                app.click(pg, "q-mode-text")
                pg.locator("#q-text").fill(site.OTHER[lang])
                assert pg.locator("#decline").is_hidden()
                assert pg.locator("#reading").is_hidden()
            ready = respond(pg)
            tag = item + "-" + arm
            pg.evaluate("scrollTo(0,0)")
            public[tag + ".png"] = pg.screenshot(full_page=True)
            detail, packet, pair = inspect(pg, ready)
            public[tag + ".eqr"] = packet
            print(tag, ready, len(pair), flush=True)
            for stem, seq in (("source", pair.original), ("view", pair.reading)):
                image = app.download(pg, stem + "-png").path().read_bytes()
                screen = Image.open(BytesIO(image)).convert("RGBA")
                assert screen.size == (
                    sum(v.width for v in seq.cells),
                    max(v.height for v in seq.cells),
                )
                x = 0
                for v in seq.cells:
                    y = (screen.height - v.height) // 2
                    assert (
                        screen.crop((x, y, x + v.width, y + v.height)).tobytes()
                        == v.rgba
                    )
                    x += v.width
                public[tag + "-" + stem + ".png"] = image
            checks.append(
                dict(
                    detail=detail,
                    packet=c.digest(packet),
                    suggestion=pg.locator("#written").text_content(),
                    example=lang,
                    offer=ready,
                )
            )
        app.click(pg, "again")
        pg.locator("#p-file").wait_for(state="visible")
        verify, again = app.answer(pg, "scan")
        app.same(again, pair)
        checks.append(dict(**verify, example=lang + "-again"))
        assert pg.locator("#decline").is_hidden()
        app.click(pg, "clear")
        assert pg.locator("#written").text_content() == ""
    return checks


def original(pg, rows, pages, packets):
    counts = Counter()
    same_wire = 0
    for row in rows:
        name = row["case"]["source"]
        for field, k in (("p", "p"), ("q", "q")):
            sha = row["case"][k]
            pic = pages.read(sha + ".png")
            assert c.digest(pic) == sha
            app.deposit(pg, field, app.named(field + ".png", pic))
        ready = respond(pg)
        assert ready == row["decision"]["support"]
        record, packet, pair = inspect(pg, ready)
        assert record["support"] == row["support"]
        assert (record["from_zero"], record["end_exclusive"]) == (
            row["first"],
            row["end"],
        )
        expected = packets.read(row["packet"] + ".eqr")
        assert c.digest(expected) == row["packet"]
        same_wire += int(expected == packet)
        app.same(pair, PairedStrip.loads(expected))
        counts[name + ("-shown" if ready else "-declined")] += 1
        app.click(pg, "clear")
    return dict(
        counts=dict(counts),
        wire_identical=same_wire,
        cell_identical=sum(counts.values()),
    )


def main(pin):
    t, b = s.begin(
        "browser",
        s.R / "browser.py",
        s.R / "site.py",
        old.R / "browser.py",
        *s.TILES,
        c.check(s.path("site"), pin),
    )
    staged = s.read("site", pin)
    model = old.read("export", s.EXPORTED)
    score = s.read("score", staged["score"])
    out = s.read("outputs", score["outputs"])
    pop = s.read("reservation", out["reservation"])
    examples = {}
    for row in s.rows(out, emit.LOG):
        group = row["case"]["source"]
        shown = row["decision"]["support"]
        if group in s.SUBJECTS and shown is not None:
            examples.setdefault((group, shown), row)
    assert {True, False} == {k for _, k in examples}
    checks = {}
    public = {}
    with TemporaryDirectory(dir=s.W) as td, ZipFile(
        s.file(pop, sources.PAGES)
    ) as pages, ZipFile(s.file(out, emit.INK)) as packets, sync_playwright() as play:
        file = Path(td).resolve() / "Read.html"
        browser = play.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            version = browser.version
            with locally(staged, model) as (url, hits):
                ctx, pg, requests, failures = app.view(browser, False, False)
                pg.goto(url)
                pg.locator("#p-text").fill("Private-pass-378254")
                app.download(pg, "save").save_as(file)
                proof = app.verify_html(pg, file, model["model"]["sha"])
                app.click(pg, "clear")
                checks["desktop"] = specimens(pg, "desktop", public)
                proof["online"] = original(pg, examples.values(), pages, packets)
                assert not failures and requests == [
                    ("GET", url),
                    ("GET", url.replace(site.APP, staged["spec"]["file"])),
                ]
                ctx.close()
            ctx, pg, requests, failures = app.view(browser, True, True)
            pg.goto(file.as_uri())
            checks["phone"] = specimens(pg, "phone", public)
            proof["local"] = original(pg, examples.values(), pages, packets)
            assert (
                not failures
                and not requests
                and proof["local"] == proof["online"]
                and proof["local"]["cell_identical"] == len(examples)
            )
            ctx.close()
        finally:
            browser.close()
        retained = s.W / "EquiSymbol-Checked.html"
        for k in ("desktop", "phone"):
            assert len(checks[k]) == 6
        for x, y in zip(checks["desktop"], checks["phone"], strict=True):
            assert x["packet"] == y["packet"]
        assert (
            c.install(retained, lambda out: out.write(file.read_bytes()))
            == proof["sha"]
        )
    folder = s.A / "examples"
    folder.mkdir(exist_ok=True)
    images = {
        item: c.install(folder / item, lambda f: f.write(raw))
        for item, raw in public.items()
    }
    s.finish(
        "browser",
        t,
        b,
        site=pin,
        update=staged["update"],
        samples=checks,
        example_files=images,
        offline=proof,
        remote_phone=0,
        desktop_get=dict(hits),
        chromium=version,
        passes=staged["eligible"],
        verified_ui=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
