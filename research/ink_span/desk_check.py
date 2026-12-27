"""Replay the desk on authored questions, separate from the corpus evaluation."""

import socket
from base64 import b64decode, b64encode
import sys
from threading import Thread
from time import monotonic

from PIL import Image
from playwright.sync_api import sync_playwright, expect
import torch
from equisymbol.ink_span import desk, __main__ as cli
from equisymbol.ink_span.surface import Surface
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading, ink
from research.twin_print.draw import tile
from radial.stream_folio import Folio, Glyph, png
from radial.ilm.tokens import vocabulary, lexicon
from . import study as s, sheets
from .study import c

OUT = s.A / "desk"
LABELS = (
    (("四点", "下午四点"), ("周一",)),
    (("自然博物馆",), ("教室", "教室里", "在教室里")),
    (("昆明",), ("武汉",)),
    (("郵局對面",), ("聽故事",)),
)


def cells(v):
    points = []
    x = y = 0
    for ch in v:
        w = tile(ch, s.STYLES[1]).width
        if x + w > 1024:
            x = 0
            y += 32
        points.append((x, y, x + w, y + 32))
        x += w
    return points


def validate(files):
    d = c.orjson.loads(files["positions.json"])
    if not d["span"]:
        return None, d
    answer = reading.opaque(files["answer.eqg"])
    assert d["eqg"] == c.digest(files["answer.eqg"]) and d["png"] == c.digest(
        files["answer.png"]
    )
    assert Carrier.make(lexicon(), answer).payload == files["answer.eqg"]
    source = ink.photo(files["source.png"])
    a, b = d["span"]
    mask = Image.new("L", source.size, 255)
    for piece, box in zip(answer.cells, d["passage"][a:b], strict=True):
        crop = source.crop(box)
        assert Glyph.from_image(crop) == piece
        mask.paste(crop.convert("L"), box)
    return mask, d


def grade(mask, text, want):
    if mask is None:
        return None, False
    coords = cells(text)
    result = "".join(
        ch
        for ch, rect in zip(text, coords, strict=True)
        if mask.crop(rect).getextrema()[0] < 255
    )
    expected = Image.new("L", mask.size, 255)
    source = Surface.typed(text).picture.convert("L")
    for rect in coords:
        if mask.crop(rect).getextrema()[0] < 255:
            expected.paste(source.crop(rect), rect)
    solid = mask.tobytes() == expected.tobytes()
    return result, solid and result.strip(" ，。！？；：、,.!?;:") in want


def flavors(text):
    one = Surface.typed(text).picture
    line = Folio(tuple(Glyph.from_image(one.crop(rect)) for rect in cells(text)))
    return dict(
        tokens=vocabulary().encode(text),
        photo=png(one),
        glyphs=Carrier.make(lexicon(), line).payload,
    )


def output(payload, folder=None):
    images = {k: b64decode(v, validate=True) for k, v in payload["outputs"].items()}
    if folder is not None:
        folder.mkdir()
        for k, v in images.items():
            c.install(folder / k, lambda f: f.write(v))
    return images


def extra(url, page, first, passage, question):
    rawp = flavors(passage)
    rawq = flavors(question)
    assert (
        first["source.png"] == rawp["photo"] and first["question.png"] == rawq["photo"]
    )
    results = {}

    def field(kind, value):
        if isinstance(value, bytes):
            value = b64encode(value).decode()
        else:
            value = list(map(int, value))
        return dict(kind=kind, value=value)

    for kind in ("tokens", "photo", "glyphs", "form", "reopen"):
        if kind == "form":
            p = field("photo", png(sheets.form(passage, question, s.STYLES[1])[0]))
            q = None
        elif kind == "reopen":
            if "answer.eqg" not in first:
                results[kind] = dict(status="no_stream")
                continue
            p = field("glyphs", first["answer.eqg"])
            q = field("photo", rawq["photo"])
        else:
            p = field(kind, rawp[kind])
            q = field(kind, rawq[kind])
        response = page.request.post(
            url + "read",
            data=dict(passage=p, ask=q),
            headers={"Origin": url.rstrip("/")},
        )
        assert response.ok, kind
        data = response.json()
        ims = output(data)
        _, record = validate(ims)
        same = {
            x: ims.get(x) == first.get(x)
            for x in ["source.png", "question.png", "answer.eqg", "answer.png"]
        }
        same_input = same["source.png"] and same["question.png"]
        if kind in ("photo", "tokens", "glyphs"):
            assert (
                same_input
                and all(same.values())
                and ims["positions.json"] == first["positions.json"]
            )
        if kind == "reopen":
            assert png(Surface.glyphs(first["answer.eqg"]).picture) == ims["source.png"]
        results[kind] = dict(
            equal=same,
            span=record["span"],
            status=record["status"],
            hashes={k: c.digest(v) for k, v in ims.items()},
            ms=data["ms"],
        )
    return results


def browser(url):
    with sync_playwright() as driver:
        app = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
            ],
        )
        try:
            context = app.new_context(
                viewport=dict(width=1290, height=868),
                locale="zh-CN",
                accept_downloads=True,
            )
            context.route(
                "**/*",
                lambda r: r.continue_() if r.request.url.startswith(url) else r.abort(),
            )
            p = context.new_page()
            errors = []
            p.on("pageerror", lambda x: errors.append(str(x)))
            p.goto(url)
            expect(p.locator("#example")).to_be_enabled()
            assert p.evaluate("Boolean(application)")
            p.set_default_timeout(60000)
            examples = []
            first = None
            for i, pair in enumerate(LABELS):
                if i:
                    p.locator("#example").click()
                for j, want in enumerate(pair):
                    if j:
                        p.locator("#another").click()
                    passage = p.locator("#passage").input_value()
                    question = p.locator("#ask").input_value()
                    with p.expect_response(url + "read") as out:
                        p.locator("#run").click()
                    response = out.value
                    assert response.ok
                    payload = response.json()
                    expect(p.locator("#run")).to_be_enabled(timeout=60000)
                    images = output(payload, OUT / f"{i+1}-{j+1}")
                    mask, record = validate(images)
                    prediction, ok = grade(mask, passage, want)
                    examples.append(
                        dict(
                            i=i,
                            j=j,
                            passage=passage,
                            question=question,
                            prediction=prediction,
                            accepted=want,
                            correct=bool(ok),
                            files={k: c.digest(v) for k, v in images.items()},
                            span=record["span"],
                            time_ms=payload["ms"],
                        )
                    )
                    print("example", i, j, prediction, ok, flush=True)
                    if first is None:
                        first = images, passage, question
                        p.screenshot(path=OUT / "first.png", full_page=True)
                        if record["span"]:
                            with p.expect_download() as dl:
                                p.locator('a[download="answer.eqg"]').click()
                            assert dl.value.path().read_bytes() == images["answer.eqg"]
                            p.locator("#switch").click()
                        p.locator("#lang").click()
                        p.set_viewport_size(dict(width=390, height=844))
                        p.screenshot(path=OUT / "mobile.png", full_page=True)
                        assert p.evaluate(
                            "document.documentElement.scrollWidth<=innerWidth"
                        )
                        p.set_viewport_size(dict(width=1290, height=868))
                        p.screenshot(path=OUT / "english.png", full_page=True)
            checks = extra(url, p, *first)
            assert not errors, errors
            return dict(
                browser=app.version,
                examples=examples,
                correct=sum(x["correct"] for x in examples),
                checks=checks,
                screenshots=c.pins(
                    OUT / k for k in ["first.png", "mobile.png", "english.png"]
                ),
            )
        finally:
            app.close()


def main(pin):
    paths = [
        s.S / k
        for k in [
            "__main__.py",
            "answer.py",
            "desk.py",
            "desk.html",
            "desk.js",
            "desk.css",
            "surface.py",
        ]
    ]
    t, b = s.begin(
        "desk",
        s.A / "desk-protocol.md",
        s.R / "desk_check.py",
        s.R / "sheets.py",
        *paths,
    )
    verified = s.load("recount", pin)
    result = s.load("result", verified["result"])
    assert verified["matched"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = monotonic()
    net, stamp = cli.restore(s.W, "cpu", None if result["qualified"] else "predict")
    elapsed = monotonic() - start
    OUT.mkdir(exist_ok=False)
    with desk.Desk(net, stamp, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            measured = browser("http://" + server.host + "/")
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", server.server_port)) != 0
    s.publish("desk", t, b, recount=pin, stamp=stamp, load_s=elapsed, **measured)


if __name__ == "__main__":
    main(*sys.argv[1:])
