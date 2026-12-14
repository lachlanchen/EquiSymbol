"""Verify real browser transport through one temporary context of the current project CDP.

A model-free fixture checks controls. Only 'live' emits a public report.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from threading import Thread, Lock
from types import SimpleNamespace
from time import perf_counter
from urllib.request import urlopen
import sys
from PIL import Image

from radial import stream_passage as handler, stream_glance_desk as model
from radial.stream_folio import Glyph, Folio, png
from radial.stream_ink_sheet import unpack
from radial.stream_exchange import dumps, loads
from radial.stream_edges import Edges
from radial.stream_glance_cpu import Selection
from radial.stream_token_marks import vocabulary, partner_bytes
from radial.glyph_input import GlyphInput
from research import check_stream_canvas as browser
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

PUBLIC = Path("evidence/stream-v1/page-encoder/glance/desk/")
PRIVATE = Path(".local/stream-v1/page-encoder/glance/desk/")
PLAN = "7fbe8ca3908cc9c0e9b3f52bcb578e9f228200244639d8df41b4d1ed3c736517"
FILES = (
    "research/check_excerpt_browser.py",
    "radial/stream_passage.py",
    "radial/stream_glance_desk.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_desk.py",
    "radial/desk/excerpt.js",
    "radial/desk/excerpt.css",
    "radial/desk/excerpt.html",
)


class TransportOnly:
    def select(self, q, p):
        # Exercise variable length transport. No result from this stub may be scored or published.
        start = (len(p) - 1) // 3
        ed = Edges(start, min(len(p) - start, 4))
        return Selection(ed.subset(p), ed.pack(), start, 0.125, None)


@contextmanager
def host(joint, live):
    handler.install()
    if live:
        yield "http://127.0.0.1:8180"
        return
    app = SimpleNamespace(
        busy=Lock(),
        signature="transport",
        leaves={},
        samples={},
        agent=SimpleNamespace(joint=joint, guard=Lock()),
        excerpt=model.Excerpt(joint, "unfitted-transport", camera=GlyphInput(), reader=TransportOnly()),
    )
    app.handle = lambda obj, send: handler.ReadingDesk.handle(app, obj, send)
    with handler.base.Loopback(app, 0) as server:
        work = Thread(target=server.serve_forever, daemon=True)
        work.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            work.join()


def wait(page, expr):
    page.wait_for_function("()=>(" + expr + ")", timeout=40000)


def screen(item):
    tiles = []
    for b in item["pictures"]:
        with Image.open(BytesIO(b64decode(b, validate=True))) as im:
            tiles.append(Glyph.from_image(im))
    f = Folio(tuple(tiles[i] for i in item["order"]))
    assert f.fingerprint == item["ink"]
    return f


def inspect(p, host, where, live, joint):
    issues = []
    p.on("pageerror", lambda e: issues.append(str(e)))
    requests = []

    def record(r):
        if r.url == host + "/api/glyph" and r.method == "POST":
            obj = r.post_data_json
            assert (
                set(obj) <= set(("op", "question", "page", "projection", "edit"))
                and obj["op"] == "excerpt"
            )
            requests.append(obj)

    p.on("request", record)
    p.add_init_script(browser.ui.HOOK)

    def submit(fn=None):
        prior = len(requests)
        if not fn:
            fn = p.locator("#submit").click
        with p.expect_response(lambda r: r.url == host + "/api/glyph", timeout=40000) as called:
            fn()
        result = json.loads(called.value.body())
        wait(p, "!locked")
        assert not p.locator("#status").text_content(), p.locator("#status").text_content()
        assert "error" not in result, result.get("error")
        assert len(requests) == prior + 1 and p.evaluate("active.result.ink") == result["result"]["ink"]
        assert result["model"] == (model.FIT if live else "unfitted-transport")
        ink = screen(result["page"])
        screen(result["question"])
        r = result["result"]
        pointer, errors = Edges.receive(b64decode(r["address"]))
        assert (
            not any(errors) and pointer.left == r["start"] and pointer.length + r["start"] == r["stop"]
        )
        selected = pointer.subset(ink)
        assert (
            unpack(b64decode(r["sheet"])) == Folio.join([b64decode(v) for v in r["frames"]]) == selected
        )
        assert selected.fingerprint == r["ink"] == r["packet"]["surface"]
        assert joint.read(loads(b64decode(r["packet"]["eqg"]), joint)).cells.strip_labels() == selected
        assert p.locator("#r button").count() == len(selected) == p.locator("#p .selected").count()
        assert not issues, issues
        return result, selected, ink

    def click(name):
        return lambda: p.locator(name).click()

    def file(name, data, mime="image/png"):
        return dict(name=name, mimeType=mime, buffer=data)

    def book(lang):
        p.goto(host + "/excerpt?lang=" + lang)
        wait(p, 'document.querySelector("#question")?.value.length>1')

    def reply(run):
        r = run["result"]
        return dict(
            model=run["model"],
            page=run["page"]["ink"],
            q=run["question"]["ink"],
            start=r["start"],
            stop=r["stop"],
            ink=r["ink"],
            reading=None if run["projection"] is None else run["projection"]["text"],
            time=run["seconds"],
        )

    def take(fn):
        p.evaluate("window.saved=null")
        fn()
        wait(p, "!!window.saved")
        return bytes(p.evaluate("window.saved")[1])

    def restore(s):
        p.locator("#page").fill(s)

    def pg_file(name, data):
        p.locator(".field .open").last.set_input_files(file(name, data))
        wait(p, "form.page.files.length===1")

    mark = Image.new("RGBA", (31, 23), (255, 110, 17, 0))
    for a in range(19):
        mark.putpixel((a + 5, 2 + a), (90, 32, 184, 255))
        mark.putpixel((24 - a, a + 2), (5, 154, 78, 155))
    opaque = png(mark)
    tests = {}
    for lang in ("zh", "en"):
        book(lang)
        initial, answer, cells = submit()
        original = p.locator("#page").input_value()
        assert cells == GlyphInput().inspect(original).visual
        browser.snap(p, where, lang + "-initial")
        assert take(click("#downloads button:nth-child(1)")) == b64decode(
            initial["result"]["packet"]["eqg"]
        )
        assert take(click("#downloads button:nth-child(2)")) == b64decode(initial["result"]["sheet"])
        assert take(click("#downloads button:nth-child(3)")) == b64decode(initial["result"]["address"])
        assert take(click("#downloads button:nth-child(4)")) == b64decode(initial["result"]["frames"][0])
        p.locator("#r button").first.focus()
        p.keyboard.press("End")
        assert p.evaluate("focusMark.i") == len(answer) - 1
        p.keyboard.press("Home")
        png0 = take(click("#save"))
        assert png0 == png(answer.cells[0].original())
        patched, patch, page2 = submit(
            lambda: p.locator("#substitute").set_input_files(file("draw.png", opaque))
        )
        loc = initial["result"]["start"]
        assert page2.cells[loc].rgba == mark.tobytes()
        assert all(
            a == b for i, (a, b) in enumerate(zip(cells.cells, page2.cells, strict=True)) if i != loc
        )
        if patched["result"]["start"] <= loc < patched["result"]["stop"]:
            assert patched["projection"]["text"] is None
        browser.snap(p, where, lang + "-edited")
        recovered, again, same = submit(click("#original"))
        assert again == answer and same == cells and recovered["result"] == initial["result"]
        p.locator("#swap").click()
        switched, _, _ = submit()
        assert p.locator("#page").input_value() != original
        assert p.locator("#question").input_value() == p.evaluate("values.question")
        browser.snap(p, where, lang + "-swapped")
        p.locator("#swap").click()
        typed, _, _ = submit()
        assert typed["result"] == initial["result"]
        silent, first, _ = submit(click("#names"))
        assert silent["projection"] is None and first == answer
        p.locator("#paste").click()
        assert p.evaluate("form.page.files.length") == 1
        _, _, more = submit()
        assert more.cells[-1] == answer.cells[0] and more.cells[:-1] == cells.cells
        tests[lang] = dict(original=reply(initial), exchanged=reply(switched), edit=reply(patched))
        p.locator("#example").click()
        modes = {
            "bytes": [b64encode(bytes([i])).decode() for i in original.encode()],
            "native": vocabulary().encode(original),
        }
        if live:
            modes["partner"] = partner_bytes().encode(original)
        for kind, values in modes.items():
            p.locator(".field .kind").last.select_option(kind)
            restore(json.dumps(values))
            repeated, _, source = submit()
            assert source == cells and repeated["result"] == initial["result"]
        tests[lang].update(tokens=list(modes), reordered=None)
        if len(answer) >= 2:
            at = initial["result"]["start"]
            changed = list(cells.cells)
            changed[at], changed[at + 1] = changed[at + 1], changed[at]
            switched_ink = Folio(tuple(changed))
            p.locator("#example").click()
            restore("")
            pg_file("reordered.eqg", dumps(joint.encode(switched_ink)))
            rerun, chosen, picture = submit()
            assert picture == switched_ink and rerun["question"] == initial["question"]
            assert rerun["projection"] is None or rerun["projection"]["text"] is None
            first = rerun["result"]["start"]
            names = GlyphInput().inspect(original).index[0]["offsets"]
            audit = [original[a:b] for a, b in zip(names, names[1:])]
            audit[at], audit[at + 1] = audit[at + 1], audit[at]
            tests[lang]["reordered"] = dict(
                **reply(rerun),
                same_address=first == at and len(chosen) == len(answer),
                visible_change=cells != switched_ink,
                audit_only="".join(audit[first : first + len(chosen)]),
            )
            browser.snap(p, where, lang + "-reordered")
        if live:
            p.locator("#example").click()
            restore("")
            bitmap = png(cells.canvas(columns=24, side=32))
            pg_file("page.png", bitmap)
            assert p.locator(".field .files select").input_value() == "photo"
            picture_call, _, segmented = submit()
            assert picture_call["projection"] is None or picture_call["projection"]["text"] is None
            tests[lang].update(
                photo=dict(
                    **reply(picture_call),
                    source_cells=len(cells),
                    produced_cells=len(segmented),
                    source_axes=picture_call["axes"],
                )
            )
            browser.snap(p, where, lang + "-photo")
        for key, payload in [
            ("data.eqg", b64decode(initial["result"]["packet"]["eqg"])),
            ("page.html", b64decode(initial["result"]["sheet"])),
        ]:
            p.locator("#example").click()
            restore("")
            pg_file(key, payload)
            saved, _, source = submit()
            assert source == answer
            assert saved["projection"] is None or saved["projection"]["text"] is None
        p.locator("#example").click()
        restore("")
        pg_file("single.png", opaque)
        p.locator(".field .files select").select_option("mark")
        _, _, atom = submit()
        assert len(atom) == 1 and atom.cells[0].rgba == mark.tobytes()
    p.set_viewport_size(dict(width=390, height=844))
    book("zh")
    submit()
    browser.snap(p, where, "narrow")
    assert not issues, issues
    return dict(cases=tests, requests=len(requests), errors=issues)


def main(mode):
    t = perf_counter()
    cg = cpu()
    if mode not in ("fixture", "live"):
        raise ValueError(mode)
    live = mode == "live"
    output = PUBLIC / "browser.json"
    assert __debug__ and sha(PUBLIC / "plan.md") == PLAN
    if live and (not model.FIT or output.exists()):
        raise ValueError("No signed release or already tested")
    folder = PRIVATE / mode
    folder.mkdir(parents=True, exist_ok=True)
    joint = browser.language()[1]
    code = {k: sha(k) for k in FILES}
    with host(joint, live) as base, browser.background() as p:
        for name in ("/excerpt", "/excerpt.css", "/excerpt.js"):
            with urlopen(base + name, timeout=5) as answer:
                assert answer.read() == handler.base.UI[name][1].read_bytes()
        try:
            result = inspect(p, base, folder, live, joint)
        except BaseException:
            try:
                print(
                    p.evaluate(
                        '[document.querySelector("#status")?.innerText,document.querySelector("#submit")?.disabled]'
                    )
                )
                p.screenshot(path=folder / "problem.png")
            finally:
                raise
    assert code == {k: sha(k) for k in FILES}
    if live:
        screens = {p.name: sha(p) for p in folder.glob("*.png") if p.name != "problem.png"}
        write(output, dict(result=result, protocol=PLAN, code=code, cost=receipt(cg, t), images=screens))
        print(sha(output), result["requests"])
    else:
        print("Form controls verified without a model", result["requests"])


if __name__ == "__main__":
    main(*sys.argv[1:])
