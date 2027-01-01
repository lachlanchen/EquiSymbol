"""Acceptance via visible controls. The application exposes no test endpoint."""

from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from zipfile import ZipFile

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from equisymbol.open_reading import bundle
from equisymbol.paired_stream import PairedStrip
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from . import emit, reserve as r, site, study as s
from .study import c

DEMO = {"en": "Green Street Library", "zh": "海滨图书馆"}
OTHER = {"en": "Where does the group meet on Friday?", "zh": "大家下午去哪里参观？"}


@contextmanager
def locally(staged, model):
    hits = Counter()
    pages = {
        "/read.html": (s.file(staged, site.APP), "text/html; charset=utf-8"),
        "/" + staged["spec"]["file"]: (
            s.file(model, bundle.MODEL),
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
        yield f"http://127.0.0.1:{server.server_port}/read.html", hits
    finally:
        server.shutdown()
        owner.join()
        server.server_close()


def custom():
    image = Image.new("RGB", (31, 29), (251, 241, 237))
    brush = ImageDraw.Draw(image)
    brush.polygon(
        [(6, 7), (14, 6), (19, 12), (25, 14), (9, 23)], outline="#173f64", width=2
    )
    brush.line((11, 4, 9, 25, 18, 18), fill="#b3561b", width=2)
    art = Glyph.from_image(image)
    assert lexicon().known(art) is None
    cell = lexicon().alphabet.spelling.cell
    mixed = Folio((cell("土"), art, cell("A"), art, cell("β")))
    return PairedStrip(mixed, mixed)


def named(label, data):
    return dict(
        name=label,
        mimeType="image/png" if label.endswith(".png") else "application/octet-stream",
        buffer=data,
    )


def view(browser, phone, offline):
    args = dict(
        viewport={"width": 390, "height": 844}
        if phone
        else {"width": 1366, "height": 950},
        is_mobile=phone,
        has_touch=phone,
        device_scale_factor=1,
        accept_downloads=True,
        locale="zh-CN" if phone else "en-GB",
        offline=offline,
    )
    ctx = browser.new_context(**args)
    pg = ctx.new_page()
    requests = []
    failures = []
    pg.set_default_timeout(45000)
    pg.on(
        "request",
        lambda req: requests.append((req.method, req.url))
        if req.url.startswith(("http:", "https:", "ws:", "wss:"))
        else None,
    )
    pg.on("pageerror", lambda err: failures.append(str(err)))
    pg.on(
        "console",
        lambda msg: failures.append(msg.text) if msg.type == "error" else None,
    )
    pg.on("dialog", lambda dlg: dlg.accept())
    return ctx, pg, requests, failures


def deposit(pg, where, content):
    pg.locator("#" + where + "-open").set_input_files(content)
    pick = pg.locator("#" + where + "-file")
    pick.wait_for(state="visible")
    if content["name"].endswith(".png"):
        pick.locator("img").wait_for(state="visible")
    pg.wait_for_function(
        '([where,name])=>document.getElementById(where+"-file").textContent.includes(name)',
        arg=[where, content["name"]],
    )


def click(pg, k):
    pg.locator("#" + k).click()


def download(pg, key):
    with pg.expect_download() as saving:
        click(pg, key)
    ret = saving.value
    assert ret.failure() is None
    return ret


def answer(pg, button="ask", success=True):
    start = perf_counter()
    click(pg, button)
    pg.wait_for_function("""()=>!document.getElementById('ask').disabled &&
      (!document.getElementById('reading').hidden || document.getElementById('note').classList.contains('error'))""")
    elapsed = perf_counter() - start
    problem = pg.locator("#note.error")
    if not success:
        assert problem.count() and pg.locator("#reading").is_hidden()
        return dict(status="unavailable", seconds=elapsed), None
    if problem.count():
        raise ValueError(problem.inner_text())
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    data = json.loads(pg.locator("#stats").text_content())
    raw = download(pg, "pair").path().read_bytes()
    pair = PairedStrip.loads(raw)
    assert data["marks"] == len(pair)
    assert pair.original.fingerprint == data["original_sha256"]
    assert pair.reading.fingerprint == data["reading_sha256"]
    text = "".join(lexicon().known(v) or "\ufffc" for v in pair.reading.cells)
    assert text == pg.locator("#written").text_content()
    return dict(
        status="chosen",
        seconds=elapsed,
        original=pair.original.fingerprint,
        reading=pair.reading.fingerprint,
        packet=c.digest(raw),
        length=len(pair),
        start=data.get("from_zero"),
        stop=data.get("end_exclusive"),
        ms=data["compute_ms"],
        literal=data["literal"],
    ), pair


def same(one, other):
    assert len(one) == len(other)
    for a, b in ((one.original, other.original), (one.reading, other.reading)):
        assert a.fingerprint == b.fingerprint
        for i, j in zip(a.cells, b.cells, strict=True):
            assert (i.width, i.height, i.rgba) == (j.width, j.height, j.rgba)


def verify_html(pg, source, label):
    doc = source.read_bytes()
    assert b'id="payload">' in doc
    assert (
        c.digest(
            __import__("base64").b64decode(
                doc.split(b'id="payload">', 1)[1].split(b"</script>", 1)[0],
                validate=True,
            )
        )
        == label
    )
    assert b"Private-pass-378254" not in doc
    assert b"private-frame.png" not in doc
    return dict(sha=c.digest(doc), size=len(doc))


def exercise(pg, tag, work, held, images, raw, tagged, public, phone):
    # Save only images of separately authored examples. No evaluation text is public.
    result = []
    for ident, lang in enumerate(("en", "zh")):
        click(pg, "example-" + lang)
        pg.locator("#p-file img").wait_for(state="visible")
        pg.locator("#q-file img").wait_for(state="visible")
        demo, pair = answer(pg)
        text = pg.locator("#written").text_content()
        demo.update(
            example=lang,
            language=lang,
            actual=text,
            expected=DEMO[lang],
            correct=text.strip(" .。") == DEMO[lang],
        )
        print(tag, lang, "sample", text, flush=True)
        result.append(demo)
        label = tag + "-" + lang
        pg.evaluate("window.scrollTo(0,0)")
        public[label + ".png"] = pg.screenshot(full_page=True)
        public[label + ".eqr"] = download(pg, "pair").path().read_bytes()
        assert c.digest(public[label + ".eqr"]) == demo["packet"]
        for k, seq in (("source", pair.original), ("view", pair.reading)):
            data = download(pg, k + "-png").path().read_bytes()
            picture = Image.open(BytesIO(data)).convert("RGBA")
            # Short examples fit on one strip. Compare every placed pixel.
            assert picture.size == (
                sum(g.width for g in seq.cells),
                max(g.height for g in seq.cells),
            )
            x = 0
            for g in seq.cells:
                y = (picture.height - g.height) // 2
                assert (
                    picture.crop((x, y, x + g.width, y + g.height)).tobytes() == g.rgba
                )
                x += g.width
            public[label + "-" + k + ".png"] = data
        click(pg, "tech")
        for k, seq in (("source", pair.original), ("view", pair.reading)):
            payload = download(pg, k + "-eqg").path().read_bytes()
            restored = Carrier.receive(lexicon(), payload)
            assert (
                not restored.corrections and seq.fingerprint == restored.ink.fingerprint
            )
        click(pg, "tech")
        # Keep the page and replace just the question with typed text.
        click(pg, "q-mode-text")
        pg.locator("#q-text").fill(OTHER[lang])
        extra, other = answer(pg)
        extra.update(
            example=lang + "-changed", actual=pg.locator("#written").text_content()
        )
        result.append(extra)
        click(pg, "again")
        pg.locator("#p-file").wait_for(state="visible")
        replay, copy = answer(pg, "scan")
        same(other, copy)
        result.append(dict(replay, example=lang + "-second-reading"))
        click(pg, "clear")
        # A previously unseen development page. Require the same span and both exact layers.
        p = next(x for x in held if x["lang"] == lang)
        for side, q in enumerate(p["items"]):
            for mode in ("print", "typed"):
                if mode == "print":
                    for k, key in (("p", p["photo"]), ("q", q["png"])):
                        photo = images.read(key + ".png")
                        assert c.digest(photo) == key
                        deposit(pg, k, named(k + ".png", photo))
                else:
                    pg.locator("#p-text").fill(p["passage"])
                    pg.locator("#q-text").fill(q["text"])
                ref = tagged[p["pid"], side, mode]
                judged, receipt = answer(pg, success=ref["status"] == "chosen")
                if receipt:
                    same(receipt, PairedStrip.loads(raw.read(ref["packet"] + ".eqr")))
                    assert (judged["start"], judged["stop"]) == (
                        ref["first"],
                        ref["end"],
                    )
                    assert pg.locator("#written").text_content() == ref["answer"]
                result.append(
                    dict(judged, development=p["pid"], lang=lang, side=side, arm=mode)
                )
                click(pg, "clear")
    # A shape for which there is no Unicode or trained-class shortcut.
    special = custom()
    blob = Carrier.make(lexicon(), special.original).payload
    deposit(pg, "p", named("literal.eqg", blob))
    item, received = answer(pg, "scan")
    same(received, special)
    assert item["literal"] == 2
    click(pg, "again")
    _, received = answer(pg, "scan")
    same(received, special)
    result.append(dict(item, example="unclassified"))
    click(pg, "clear")
    plain = "同一段字 Open reading. 一二三。"
    pg.locator("#p-text").fill(plain)
    typed, tpc = answer(pg, "scan")
    click(pg, "tech")
    ids = download(pg, "tokens").path().read_bytes()
    click(pg, "tech")
    click(pg, "clear")
    click(pg, "p-mode-tokens")
    pg.locator("#p-text").fill(ids.decode())
    recalled, piece = answer(pg, "scan")
    same(tpc, piece)
    assert pg.locator("#written").text_content() == plain
    result.append(dict(recalled, example="ids"))
    click(pg, "clear")
    pg.locator("#p-text").fill("A" * 960)
    pg.locator("#q-text").fill("Q")
    answer(pg, success=False)
    click(pg, "clear")
    damaged = special.eqr[:-1] + bytes([special.eqr[-1] ^ 1])
    deposit(pg, "p", named("bad.eqr", damaged))
    answer(pg, "scan", success=False)
    click(pg, "clear")
    return dict(rows=result, refusals=["limit", "checksum"])


def main(pin):
    t, b = s.begin(
        "browser",
        s.R / "browser.py",
        s.R / "site.py",
        s.R / "emit.py",
        *s.TILES,
        c.check(s.path("site"), pin),
    )
    staged = s.read("site", pin)
    model = s.read("export", staged["export"])
    score = s.read("score", staged["score"])
    panel, items, _ = emit.plan(model)
    tag = s.read("outputs", score["outputs"])
    tagged = {(x["pid"], x["side"], x["arm"]): x for x in s.rows(tag, emit.LOG)}
    assert len(tagged) == len(items) * 6
    public = {}
    runs = {}
    with TemporaryDirectory(prefix="browser-", dir=s.W) as storage, ZipFile(
        s.file(panel, r.PAGES)
    ) as images, ZipFile(s.file(tag, emit.INK)) as raw, sync_playwright() as driver:
        work = Path(storage)
        offline = work / "Read.html"
        browser = driver.chromium.launch(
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
                ctx, pg, requests, failures = view(browser, False, False)
                pg.goto(url)
                print("loaded", failures, flush=True)
                pg.locator("#p-text").fill("Private-pass-378254")
                deposit(
                    pg,
                    "q",
                    named("private-frame.png", site.examples()["en"]["question"]),
                )
                download(pg, "save").save_as(offline)
                html = verify_html(pg, offline, model["model"]["sha"])
                click(pg, "clear")
                runs["desktop"] = exercise(
                    pg, "desktop", work, items, images, raw, tagged, public, False
                )
                print("desktop", hits, failures, flush=True)
                assert not failures and requests == [
                    ("GET", url),
                    ("GET", url.replace("read.html", staged["spec"]["file"])),
                ]
                assert hits == {"/read.html": 1, "/" + staged["spec"]["file"]: 1}
                ctx.close()
            ctx, pg, requests, failures = view(browser, True, True)
            pg.goto(offline.resolve().as_uri())
            print("offline", failures, flush=True)
            assert pg.locator("#save").is_hidden()
            runs["phone"] = exercise(
                pg, "phone", work, items, images, raw, tagged, public, True
            )
            print("phone", requests, failures, flush=True)
            assert not requests and not failures
            ctx.close()
        finally:
            browser.close()
    for d, m in zip(runs["desktop"]["rows"], runs["phone"]["rows"], strict=True):
        for key in (d.keys() | m.keys()) - {"seconds", "ms", "packet"}:
            assert m[key] == d[key]
    path = s.A / "examples"
    path.mkdir(exist_ok=True)
    files = {
        name: c.install(path / name, lambda f: f.write(data))
        for name, data in public.items()
    }
    s.finish(
        "browser",
        t,
        b,
        site=pin,
        score=staged["score"],
        viewports=runs,
        model=model["model"]["sha"],
        chromium=version,
        example_files=files,
        offline=html,
        desktop_get=hits,
        phone_remote_requests=0,
        console_errors=0,
        passes=staged["eligible"],
        mobile_viewport=[390, 844],
        desktop_viewport=[1366, 950],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
