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

from equisymbol.paired_stream import PairedStrip
from research.open_reading import browser as app
from . import study as s, site, emit
from research.evidence_pass import browser as optional
from .study import c


@contextmanager
def locally(staged, model):
    hits = Counter()
    pages = {
        "/read-page.html": (s.file(staged, site.APP), "text/html; charset=utf-8"),
        "/" + staged["spec"]["file"]: (
            c.check(Path("docs") / model["file"], model["sha"]),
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
        yield f"http://127.0.0.1:{server.server_port}/read-page.html", hits
    finally:
        server.shutdown()
        owner.join()
        server.server_close()


def specimens(pg, name, public, angled):
    records = []
    for lang in ("tc", "zh", "en"):
        if lang != "en":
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
        check["earlier_example"] = actual == (
            {"tc": "海濱圖書館"}.get(lang) or app.DEMO[lang]
        )
        shift = json.loads(pg.locator("#stats").text_content())["column_shift_px"]
        if lang != "tc" and angled:
            assert shift["passage"] * shift["question"] < 0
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
        pg.locator("#q-text").fill(
            ({"tc": "大家下午去哪裡參觀？"}.get(lang) or site.rotation.OTHER[lang])
        )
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


def select(out):
    choice = {}
    for row, (_, page, q) in zip(s.rows(out, emit.LOG), emit.cases(), strict=True):
        key = row["case"]
        if "result" not in row:
            continue
        name = key["part"]
        if name == "museum" and key["donor"]:
            continue
        if name == "support":
            m = (
                name
                + "-"
                + key["source"]
                + "-"
                + ("yes" if row["result"]["accepted"] else "no")
            )
        else:
            m = name + "-" + key["lang"]
        choice.setdefault(m, (row, page, q))
    assert {x.split("-")[0] for x in choice} == {
        "support",
        "museum",
        "upright",
        "traditional",
        "tilted",
    }
    assert {"no", "yes"} <= {x.split("-")[-1] for x in choice}
    return choice


def toggle(pg, state):
    sel = pg.locator("#check")
    if state != sel.is_checked():
        sel.click()
    assert sel.is_checked() == state


def original(pg, panel, packets, enable):
    checked = Counter()
    if enable:
        toggle(pg, False)
    for group, (row, page, query) in panel.items():
        inputs = zip(("p", "q"), (page, query), strict=True)
        for key, raw in inputs:
            if isinstance(raw, str):
                app.click(pg, key + "-mode-text")
                pg.locator("#" + key + "-text").fill(raw)
            else:
                app.deposit(pg, key, app.named(key + ".png", raw))
        first, pair = app.answer(pg)
        expected = packets.read(row["layer"] + ".eqr")
        assert c.digest(expected) == first["packet"] == row["layer"]
        app.same(pair, PairedStrip.loads(expected))
        r = row["result"]
        assert [first["start"], first["stop"]] == r["bounds"]
        checked["visible"] += 1
        if enable:
            ready = r["accepted"]
            toggle(pg, True)
            stat, raw, replayed = optional.inspect(pg, ready)
            app.same(pair, replayed)
            assert (
                raw == expected and stat["checked"] and stat["support"] == r["support"]
            )
            checked["shown" if ready else "withheld"] += 1
            toggle(pg, False)
            assert pg.locator("#reading").is_visible()
            assert app.download(pg, "pair").path().read_bytes() == expected
        app.click(pg, "again")
        pg.locator("#p-file").wait_for(state="visible")
        read, copy = app.answer(pg, "scan")
        assert read["packet"] == row["second"]
        app.same(pair, copy)
        checked["reentered"] += 1
        app.click(pg, "clear")
    if enable:
        assert checked["withheld"] > 0 and checked["shown"] > 0
    return dict(checked)


def main(pin):
    t, b = s.begin(
        "browser",
        s.R / "browser.py",
        s.R / "site.py",
        s.R / "emit.py",
        "research/open_reading/browser.py",
        "research/evidence_pass/browser.py",
        "equisymbol/paired_stream.py",
        "radial/ilm/tokens.py",
        *s.TILES,
        c.check(s.path("site"), pin),
    )
    staged = s.read("site", pin)
    score = s.read("score", staged["score"])
    export = s.read("export", staged["export"])
    assert staged["eligible"] and score["decision"]["direct"]
    out = s.read("outputs", score["source"])
    model = staged["spec"]
    panel = select(out)
    examples = {}
    public = {}
    with TemporaryDirectory(dir=s.W) as td, ZipFile(
        s.file(out, emit.PICTURES)
    ) as packets, sync_playwright() as pw:
        page = Path(td).resolve() / site.OFFLINE
        browser = pw.chromium.launch(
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
                ctx, pg, requests, errors = app.view(browser, False, False)
                pg.goto(url)
                pg.locator("#p-text").fill("Private-pass-378254")
                app.download(pg, "save").save_as(page)
                proof = app.verify_html(pg, page, model["sha"])
                app.click(pg, "clear")
                examples["desktop"] = specimens(pg, "desktop", public, export["tilt"])
                proof["online"] = original(pg, panel, packets, staged["support"])
                assert not errors and requests == [
                    ("GET", url),
                    ("GET", url.replace(site.APP, model["file"])),
                ]
                ctx.close()
            ctx, pg, requests, errors = app.view(browser, True, True)
            pg.goto(page.as_uri())
            examples["phone"] = specimens(pg, "phone", public, export["tilt"])
            proof["local"] = original(pg, panel, packets, staged["support"])
            assert not errors and not requests and proof["local"] == proof["online"]
            ctx.close()
        finally:
            browser.close()
        assert len(examples["desktop"]) == 9
        for x, y in zip(examples["desktop"], examples["phone"], strict=True):
            assert x["packet"] == y["packet"]
        assert proof["online"]["visible"] == proof["online"]["reentered"] == len(panel)
        assert (
            c.install(s.W / site.OFFLINE, lambda fd: fd.write(page.read_bytes()))
            == proof["sha"]
        )
    pictures = {
        k: c.install(s.A / "examples" / k, lambda fd: fd.write(v))
        for k, v in public.items()
    }
    s.finish(
        "browser",
        t,
        b,
        site=pin,
        example_files=pictures,
        engine=staged["engine"],
        samples=examples,
        panel={k: r["index"] for k, (r, _, _) in panel.items()},
        offline=proof,
        remote_phone=0,
        desktop_get=dict(hits),
        chromium=version,
        verified_ui=True,
        passes=staged["eligible"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
