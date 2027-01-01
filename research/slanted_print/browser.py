"""Read through ordinary UI controls on desktop and the saved offline page."""

from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol.open_reading import bundle
from equisymbol.paired_stream import PairedStrip
from research.open_reading import browser as app
from . import study as s, site, emit, reserve as r
from .study import old, c


@contextmanager
def locally(staged, model):
    hits = Counter()
    pages = {
        "/read-angle.html": (s.file(staged, site.APP), "text/html; charset=utf-8"),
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
        yield f"http://127.0.0.1:{server.server_port}/read-angle.html", hits
    finally:
        server.shutdown()
        owner.join()
        server.server_close()


def specimens(pg, name, public):
    records = []
    for lang in ("zh", "en"):
        if lang == "zh":
            if not pg.locator("html").get_attribute("lang").startswith("zh"):
                app.click(pg, "language")
            assert pg.locator("#ask").text_content() == "查找答案"
        elif pg.locator("html").get_attribute("lang") != "en":
            app.click(pg, "language")
        app.click(pg, "example-" + lang)
        for field in ("p", "q"):
            pg.locator("#" + field + "-file img").wait_for(state="visible")
        check, original = app.answer(pg)
        item = name + "-" + lang
        actual = pg.locator("#written").text_content()
        assert actual == app.DEMO[lang]
        shift = __import__("json").loads(pg.locator("#stats").text_content())[
            "column_shift_px"
        ]
        assert shift["page"] * shift["question"] < 0
        assert "px" in pg.locator("#why").text_content()
        check["shift"] = shift
        records.append(dict(**check, example=lang, reply=actual))
        print(name, lang, actual, flush=True)
        pg.evaluate("window.scrollTo(0,0)")
        public[item + ".png"] = pg.screenshot(full_page=True)
        public[item + ".eqr"] = app.download(pg, "pair").path().read_bytes()
        assert c.digest(public[item + ".eqr"]) == check["packet"]
        for key, seq in (("source", original.original), ("view", original.reading)):
            sheet = app.download(pg, key + "-png").path().read_bytes()
            picture = Image.open(BytesIO(sheet)).convert("RGBA")
            assert picture.size == (
                sum(x.width for x in seq.cells),
                max(x.height for x in seq.cells),
            )
            a = 0
            for mark in seq.cells:
                v = (picture.height - mark.height) // 2
                assert (
                    picture.crop((a, v, a + mark.width, v + mark.height)).tobytes()
                    == mark.rgba
                )
                a += mark.width
            public[item + "-" + key + ".png"] = sheet
        app.click(pg, "q-mode-text")
        pg.locator("#q-text").fill(site.OTHER[lang])
        extra, second = app.answer(pg)
        records.append(
            dict(
                **extra,
                example=lang + "-changed",
                reply=pg.locator("#written").text_content(),
            )
        )
        public[item + "-second.eqr"] = app.download(pg, "pair").path().read_bytes()
        assert c.digest(public[item + "-second.eqr"]) == extra["packet"]
        app.click(pg, "again")
        pg.locator("#p-file").wait_for(state="visible")
        verify, again = app.answer(pg, "scan")
        app.same(second, again)
        records.append(dict(**verify, example=lang + "-again"))
        app.click(pg, "clear")
    return records


def original(pg, rows, pages, packets, answers):
    count = 0
    for page in rows:
        for side, question in enumerate(page["inputs"][1:]):
            for k, src in (("p", page["inputs"][0]["sha"]), ("q", question["sha"])):
                photo = pages.read(src + ".png")
                assert c.digest(photo) == src
                app.deposit(pg, k, app.named(k + ".png", photo))
            record = answers[page["pid"], side]
            result, replayed = app.answer(pg, success=record["status"] == "chosen")
            if replayed:
                assert (result["start"], result["stop"]) == (
                    record["first"],
                    record["end"],
                )
                wire = packets.read(record["packet"] + ".eqr")
                assert c.digest(wire) == record["packet"]
                app.same(replayed, PairedStrip.loads(wire))
            app.click(pg, "clear")
            count += 1
    return count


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
    out = s.read("outputs", staged["outputs"])
    answers = {
        (x["pid"], x["side"]): x
        for x in s.rows(out, emit.RESULTS)
        if x["arm"] == "auto" and x["category"] == "tilted"
    }
    pop = s.read("reservation", staged["reservation"])
    plans = [next(r for r in pop["cases"] if r["lang"] == lang) for lang in s.ORIGINS]
    checks = {}
    public = {}
    with TemporaryDirectory(dir=s.W) as td, ZipFile(
        s.file(pop, r.IMAGES)
    ) as pages, ZipFile(
        s.file(out, emit.PACKETS)
    ) as packets, sync_playwright() as play:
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
                proof["online"] = original(pg, plans[:2], pages, packets, answers)
                assert not failures and requests == [
                    ("GET", url),
                    ("GET", url.replace(site.APP, staged["spec"]["file"])),
                ]
                ctx.close()
            ctx, pg, requests, failures = app.view(browser, True, True)
            pg.goto(file.as_uri())
            checks["phone"] = specimens(pg, "phone", public)
            proof["local"] = original(pg, plans[:2], pages, packets, answers)
            assert (
                not failures and not requests and proof["local"] == proof["online"] == 4
            )
            ctx.close()
        finally:
            browser.close()
        retained = s.W / "EquiSymbol-Tilted.html"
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
        engine=staged["engine"],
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
