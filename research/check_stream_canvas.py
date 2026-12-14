"""Exercise the complete canvas locally. Unsigned fixtures cannot issue an article receipt."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import Thread, Lock
from types import SimpleNamespace
from time import perf_counter
from urllib.request import urlopen
import sys

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import torch
from torch import nn

from radial import stream_canvas_desk as canvas
from radial import stream_page_fill as fill
from radial import stream_desk as desk
from radial.stream_folio import png
from research.stream_mixed_material import language
from research.stream_legend import sha, write
from research.check_stream_reading_desk import ui
from research.emit_stream_inline import cpu, receipt

HOME = Path(".local/stream-v1/page-encoder/canvas/")
PUBLIC = Path("evidence/stream-v1/page-encoder/canvas/")
SOURCE = (
    "research/check_stream_canvas.py",
    "radial/stream_desk.py",
    "radial/stream_canvas_desk.py",
    "radial/stream_page_fill.py",
    "radial/desk/canvas.css",
    "radial/desk/canvas.html",
    "radial/desk/canvas.js",
)
SVG = desk.SITE / "mark.svg"


def fixture(joint):
    torch.manual_seed(20)
    cfg = fill.Configuration(depth=2, channels=16, restore=32, hidden=80, heads=2)
    test = canvas.Canvas(joint)
    test.painter = fill.Restorer(
        nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval(),
        fill.Context(cfg).eval(),
        fill.Paint(cfg).eval(),
    )
    test.interpreter = fill.Interpreter(fill.Names().eval())
    return test


@contextmanager
def local(joint, temporary):
    if not temporary:
        yield "http://127.0.0.1:8180"
        return
    app = SimpleNamespace(
        busy=Lock(),
        signature="fixture",
        leaves={},
        samples={},
        agent=SimpleNamespace(joint=joint, guard=Lock()),
        canvas_reader=fixture(joint),
    )
    app.handle = lambda obj, send: desk.Desk.handle(app, obj, send)
    with desk.Loopback(app, 0) as srv:
        thread = Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{srv.server_port}"
        finally:
            srv.shutdown()
            thread.join()


@contextmanager
def background():
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context(accept_downloads=False, viewport=dict(width=1360, height=1000))
        try:
            page = context.new_page()
            page.set_default_timeout(19000)
            yield page
        finally:
            context.close()


def until(p, expr, arg=None):
    limit = perf_counter() + 28
    while not p.evaluate(expr, arg):
        if perf_counter() > limit:
            raise TimeoutError((expr, p.locator("#notice").text_content()[:160]))
        p.wait_for_timeout(40)


def wait(p):
    until(
        p,
        'document.querySelector("#notice") && !document.body.hasAttribute("data-busy") && document.querySelector("#state").textContent.length>0',
    )
    assert p.locator("#notice").is_hidden(), p.locator("#notice").text_content()[:200]


def snap(p, root, name):
    p.evaluate("document.fonts.ready.then(()=>Promise.all([...document.images].map(i=>i.decode())))")
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), p.evaluate(
        "[document.documentElement.scrollWidth,innerWidth]"
    )
    p.screenshot(path=root / (name + ".png"), full_page=True, animations="disabled")


def take(p, fn):
    p.evaluate("window.saved=null")
    fn()
    until(p, "!!window.saved")
    return bytes(p.evaluate("window.saved")[1])


def verify(p, url, folder, live):
    issues = []
    requests = []
    p.on("pageerror", lambda e: issues.append(str(e)))

    def trace(req):
        if req.url == url + "/api/glyph" and req.method == "POST":
            r = req.post_data_json
            requests.append(r)

    p.on("request", trace)
    p.add_init_script(ui.HOOK)
    p.goto(url + "/canvas?demo=history", wait_until="load")
    wait(p)
    assert p.locator("#source .cover").count() == 1
    assert p.locator("#result button").count() == 1
    assert [r["step"] for r in requests] == ["source", "paint"]

    def state(k):
        return p.evaluate(k)

    def go(ident):
        p.locator("#" + ident).click()
        wait(p)

    source = canvas.receive(state("page.frames"))
    first = canvas.raw(state("answer.stamps"))
    assert source.fingerprint == state("answer.source")
    old = canvas.receive(state("answer.result.frames"))
    with_originals = state("answer.positions")
    assert old == fill.Drawing(first, tuple(with_originals), len(source)).apply(source)
    assert state("readback===null")
    assert take(p, lambda: p.locator("#stampSave").click()) == first
    snap(p, folder, "ink")
    go("interpret")
    assert state("readback.digest") == sha256(first).hexdigest()
    assert set(requests[-1]) == {"op", "step", "stamps", "minimum"}
    code = take(p, lambda: p.locator("#saveEQG").click())
    doc = take(p, lambda: p.locator("#saveHTML").click())
    _, joint = language()
    assert old == canvas.unpack(doc) == joint.read(canvas.loads(code, joint)).cells.strip_labels()
    first_read = state("readback.names")
    snap(p, folder, "read")
    go("ink")
    p.locator("#loupe").click(position=dict(x=7, y=5))
    assert state("readback===null && changed")
    if not p.locator("#apply").is_enabled():
        raise ArithmeticError("not editable")
    go("apply")
    edited = canvas.raw(state("answer.stamps"))
    if edited == first:
        go("eraser")
        p.locator("#loupe").click(position=dict(x=7, y=5))
        go("apply")
        edited = canvas.raw(state("answer.stamps"))
    assert not torch.equal(fill.read_sheet(first), fill.read_sheet(edited))
    go("interpret")
    assert state("readback.digest") == sha256(edited).hexdigest()
    go("undo")
    assert canvas.raw(state("answer.stamps")) == first and state("readback===null")
    p.locator("#importInk").set_input_files(dict(name="marks.png", mimeType="image/png", buffer=edited))
    until(p, "(digest)=>answer.digest===digest", arg=sha256(edited).hexdigest())
    wait(p)
    assert canvas.raw(state("answer.stamps")) == edited
    go("undo")
    # Re-entry of image pages, without a call to the drawing or spelling head.
    for name, blob, mime, mode in [
        ("mixed.eqg", code, "application/octet-stream", "eqg"),
        ("mixed.html", doc, "text/html", "sheet"),
        ("framed.png", old.framed(), "image/png", "frames"),
    ]:
        p.locator("#upload").set_input_files(dict(name=name, mimeType=mime, buffer=blob))
        until(p, "(kind)=>sourceFile?.name===kind && page!==null", arg=name)
        wait(p)
        assert (
            canvas.receive(state("page.frames")) == old
            and state("answer===null")
            and requests[-1]["kind"] == mode
        )
    go("mixed")
    n = len(canvas.receive(state("page.frames")))
    assert n > 1 and state("answer===null")
    snap(p, folder, "mixed")
    go("english")
    go("switch")
    go("interpret")
    second = state("readback.names")
    assert state("document.documentElement.lang") == "en"
    snap(p, folder, "english")
    go("verse")
    go("next")
    assert state("selected") == 1
    go("interpret")
    p.set_viewport_size(dict(width=390, height=844))
    snap(p, folder, "phone")
    go("switch")
    p.set_viewport_size(dict(width=1280, height=840))
    p.locator("#type").select_option("shape")
    until(p, "page && answer && answer.positions.length===2")
    wait(p)
    assert requests[-2]["kind"] == "shape" and requests[-1]["step"] == "paint"
    go("interpret")
    third = state("readback.names")
    snap(p, folder, "verse")
    go("custom")
    supplied = np.random.default_rng(76).integers(0, 256, size=(33, 24, 4), dtype=np.uint8)
    # Selecting the first occupied cell must never change its RGBA plane.
    with p.expect_file_chooser() as fc:
        p.locator("#source button").first.click()
    fc.value.set_files(
        dict(name="unlisted.png", mimeType="image/png", buffer=png(Image.fromarray(supplied)))
    )
    until(p, "sourceFile?.kind==='frames' && !swap")
    wait(p)
    go("paint")
    actual = canvas.receive(state("answer.result.frames"))
    assert actual.cells[0].rgba == supplied.tobytes()
    go("forward")
    assert canvas.receive(state("page.frames")) == actual and state("answer===null")
    # Selecting a cell again removes it in the next input, before the encoder.
    p.locator("#source button").first.click()
    go("paint")
    assert state("answer.positions") == [0]
    go("unmask")
    go("paint")
    assert len(state("answer.positions")) == len(actual)
    go("clear")
    p.locator("#type").select_option("type")
    p.locator("#text").fill("阅□图像，\nlooking at □age 2.")
    p.locator("#text").press("Control+Enter")
    until(p, "answer?.positions?.length===2")
    wait(p)
    assert state("answer.positions") == [1, 17], state("answer.positions")
    go("interpret")
    threshold = state("readback.confidence")
    assert len(threshold) == 2
    marked = take(p, lambda: p.locator("#spelled").click())
    labels = joint.read(canvas.loads(marked, joint))
    assert len(labels.cells) == 2 and all(not a and not b for a, b in labels.errors)
    photo = None
    if live:
        src = Path(".local/stream-v1/open-print/interface/page.png")
        assert sha(src) == "78fcf464e68a51a7ad044b6e6f7a88b903db46e384acc60cbcbfd31b94288da5"
        p.locator("#upload").set_input_files(
            dict(name="scan.png", mimeType="image/png", buffer=src.read_bytes())
        )
        until(p, "sourceFile?.name==='scan.png' && page!==null")
        wait(p)
        assert requests[-1]["kind"] == "photo"
        photo = dict(sha=sha(src), n=len(state("page.frames")), cells=len(state("page.cells")))
    assert not issues, issues
    for query in requests:
        if query["step"] == "read":
            assert set(query) == {"op", "step", "stamps", "minimum"}
        if query["step"] == "paint":
            assert set(query) == {"op", "step", "frames", "gaps"}
    return dict(
        first_surface=source.fingerprint,
        delivery=old.fingerprint,
        png=sha256(first).hexdigest(),
        edited=sha256(edited).hexdigest(),
        packet=sha256(code).hexdigest(),
        html=sha256(doc).hexdigest(),
        stages=[q["step"] for q in requests],
        mixed=n,
        photo=photo,
        names=[first_read, second, third],
        screenshots={f.name: sha(f) for f in sorted(folder.glob("*.png"))},
    )


def main(mode):
    start = perf_counter()
    cg = cpu()
    live = mode == "live"
    if mode not in ("live", "fixture"):
        raise ValueError("live or fixture")
    if live:
        assert fill.RELEASE and fill.receipt(fill.RELEASE) and not (PUBLIC / "browser.json").exists()
    _, joint = language()
    where = HOME / "live" if live else HOME / "fixture"
    where.mkdir(parents=True, exist_ok=True)
    with local(joint, not live) as origin:
        for path in ["/canvas", "/canvas.css", "/canvas.js"]:
            with urlopen(origin + path, timeout=5) as file:
                assert file.read() == desk.UI[path][1].read_bytes()
        with background() as p:
            out = verify(p, origin, where, live)
    print(mode, len(out["stages"]), out["mixed"], out["png"], flush=True)
    if live:
        write(
            PUBLIC / "browser.json",
            dict(
                code={p: sha(p) for p in SOURCE},
                replay=fill.RELEASE,
                checks=out,
                cost=receipt(cg, start),
            ),
        )
        print(sha(PUBLIC / "browser.json"), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
