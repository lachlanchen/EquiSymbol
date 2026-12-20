"""Regression on the original subjects with the actual single-reader web interface."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
from threading import Thread
from tempfile import TemporaryDirectory
from time import monotonic
from statistics import median
import json
import sys

from PIL import Image
from playwright.sync_api import sync_playwright
import torch
import cv2

from equisymbol import reading as api, form_room
from equisymbol.visual_dialogue import reading, ink, form_answer, reference_book
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Glyph
from research.script_history import browser as examples
from research.illustrated_order import browser as control
from research.train_stream_corpus import energy

from . import score
from .score import c, d

HERE = Path("equisymbol")
RESULT = d.E / "browser.json"
TARGET = d.W / "browser"
CODE = [
    d.R / "visit.py",
    "research/script_history/browser.py",
    "research/illustrated_order/browser.py",
    "research/sight/examples.py",
    c.M / "form_answer.py",
    c.M / "intention.py",
    c.M / "chronology.py",
    c.M / "reference_book.py",
    c.M / "visual_order.py",
    c.M / "reading.py",
    *[
        HERE / (n + ".py")
        for n in ("form_room", "book_chat", "stream_room", "reading_room", "reading")
    ],
    *[HERE / "book_chat_ui" / n for n in ("forms.js", "books.js", "books.css")],
    *[HERE / "reading_ui" / n for n in ("index.html", "read.js", "read.css")],
    *[
        HERE / "interleaved_ui" / n
        for n in ("insert.js", "insert.css", "strips.js", "strips.css")
    ],
]


def counts(rows):
    titles = examples.TITLES
    if [(r["subject"], r["reverse"]) for r in rows] != [
        (a, b) for a in titles for b in (False, True)
    ]:
        raise ValueError("Missing a trial or question out of order")
    paired = {k: all(r["exact"] for r in rows if r["subject"] == k) for k in titles}
    return dict(
        subjects=len(titles),
        pairs=sum(paired.values()),
        first_pair=paired[titles[0]],
        completed=sum(r["stop"] == "stop" for r in rows),
        correct=sum(r["exact"] for r in rows),
        primary=sum(r["exact"] and not r["reverse"] for r in rows),
        reverse=sum(r["exact"] and r["reverse"] for r in rows),
        correct_opening=sum(r["right_entry"] for r in rows),
        unavailable=sum(r["stop"] is None for r in rows),
        downloaded=sum(r["answer"] is not None for r in rows),
        warm_browser_s=median([r["elapsed"] for r in rows[1:]]),
    )


def pixels(value):
    return Image.open(BytesIO(b64decode(value, validate=True))).convert("RGB")


def stream(raw):
    return reading.opaque(b64decode(raw["value"], validate=True))


def verify(info, book, subject, reverse, photo):
    drawings = info.get("drawing")
    reply = None
    hit = False
    seen = False
    stop = None
    if drawings is not None:
        assert ink.visual_hash(pixels(drawings["preview"])) == ink.visual_hash(photo)
        seen = drawings["title"] == subject
        issued = drawings["answer"]
        stop = drawings["stop"]
        if issued:
            assert stop == "stop" and drawings["page"]
            page = pixels(drawings["page"])
            reply = b64decode(issued["value"], validate=True)
            folio = reading.opaque(reply)
            for glyph, item in zip(folio.cells, drawings["forms"], strict=True):
                assert Glyph.from_image(pixels(item["image"])) == glyph
                assert Glyph.from_image(page.crop(tuple(item["box"]))) == glyph
            gold = examples.ordered(book, subject)
            if reverse:
                gold.reverse()
            assert len(set(k for k, _ in gold)) >= 2
            hit = seen and folio.cells == tuple(g for _, g in gold)
        else:
            assert not drawings["forms"] and not drawings["page"] and not stop
    return dict(
        subject=subject,
        reverse=reverse,
        exact=hit,
        right_entry=seen,
        requested=ink.visual_hash(photo),
        stop=stop,
        answer=c.digest(reply) if reply is not None else None,
    )


def token(kind, ids):
    return (
        "question.json",
        "application/json",
        json.dumps(dict(vocabulary=kind, ids=list(ids))).encode(),
    )


def put(tab, item):
    if isinstance(item, str):
        tab.locator("#question").fill(item)
        return
    filename, mime, raw = item
    with tab.expect_file_chooser() as fc:
        tab.click("#addQuestion")
    fc.value.set_files(dict(name=filename, mimeType=mime, buffer=raw))
    tab.wait_for_selector("#questionTag:visible")


def ordinary(page, server, as_page=None):
    tab = page
    tab.fill(
        "#question",
        "How many drawings are there on this page?"
        if as_page is not None
        else "Please translate into Chinese. The last train leaves at seven.",
    )
    tab.click("#send:enabled")
    tab.locator(".turn").last.locator(".actions").first.wait_for(state="attached")
    tab.locator("#send:enabled").wait_for()
    with server.running:
        _, active = next(reversed(server.tabs.values()))
        turn = active.last
        if as_page is not None:
            assert turn.page is not None and turn.page.glyphs == as_page
        else:
            assert turn.page is None
        expected = turn.glyphs.payload
    control.download(
        tab, ".turn:last-of-type .actions button:has-text('EQG') >> nth=0", expected
    )
    assert reading.opaque(expected) == turn.glyphs.ink
    return dict(
        stop=turn.result.answer.stop,
        reply=c.digest(expected),
        cells=len(turn.glyphs.ink),
    )


def capture_turn(tab):
    # Streaming responses can be evicted from the DevTools response cache.
    # Clone the one POST in the browser before the page consumes it. Do not
    # reissue the request or change the response read by the app.
    tab.evaluate(
        """() => {
          const fetch = window.fetch;
          window.captured = [];
          window.fetch = async function(...args) {
            const req = new Request(...args);
            if (new URL(req.url).pathname !== "/turn" || req.method !== "POST")
              return fetch.apply(this, args);
            const response = await fetch.apply(this, args);
            window.captured.push(response.clone().arrayBuffer().then(bytes => {
              let s = "";
              const view = new Uint8Array(bytes);
              for (let i = 0; i < view.length; i += 32768)
                s += String.fromCharCode(...view.subarray(i, i + 32768));
              return btoa(s);
            }));
            return response;
          };
        }"""
    )


def captured_body(tab):
    tab.wait_for_function("() => window.captured.length > 0")
    value = tab.evaluate("() => Promise.all(window.captured)")
    if len(value) != 1:
        raise ValueError("Expected one browser response")
    return b64decode(value[0], validate=True)


def exercise(browser, forms, http, base):
    url = f"http://127.0.0.1:{http.server_port}"
    tab = browser.new_page(viewport=dict(width=1270, height=940), accept_downloads=True)
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.set_default_timeout(60000)
    book = forms.reader.books.parent.book
    checks = []

    def start():
        tab.goto(url + "/?lang=en")
        tab.wait_for_selector("#books:enabled")
        if forms.operation == "explicit":
            tab.locator("#forms").check()

    def ask(key, user, title, rev):
        start()
        put(tab, user)
        capture_turn(tab)
        tick = monotonic()
        with tab.expect_response(url + "/turn") as got:
            tab.click("#books:enabled")
        assert got.value.status == 200 and got.value.request.method == "POST"
        data = captured_body(tab)
        elapsed = monotonic() - tick
        (base / (key + ".jsonl")).write_bytes(data)
        events = [json.loads(x) for x in data.splitlines()]
        result = events[-1]
        assert result["event"] == "done", result.get("message")
        tab.wait_for_selector("#books:enabled")
        assert not tab.locator("#error").inner_text()
        typed = examples.request(title, rev)
        row = verify(result, book, title, rev, ink.snapshot(typed))
        row.update(elapsed=elapsed, wire=c.digest(data))
        if row["answer"]:
            raw = b64decode(result["drawing"]["answer"]["value"], validate=True)
            control.download(tab, ".drawing .actions button:first-child", raw)
        row["screen"] = control.screen(tab, base / (key + ".png"))
        return result.get("drawing"), row

    initial = None
    for i, h in enumerate(examples.TITLES):
        for rev in [False, True]:
            q = examples.request(h, rev)
            item = ("request.jpg", "image/jpeg", q) if rev else q
            result, row = ask(f"case-{i:02}-{int(rev)}", item, h, rev)
            if i == 0 and not rev:
                initial = result
            checks.append(row)
    summary = counts(checks)
    probes = {}
    flags = {"request": False, "return": False, "ordinary": False}
    if initial is not None and initial.get("answer") and len(stream(initial["answer"])):
        head = examples.TITLES[0]
        text = examples.request(head, False)
        payload = b64decode(initial["request"]["value"], validate=True)
        assert reading.take(reading.opaque(payload)).spelling() == text
        tok = forms.reader.model.proc.tokenizer.encode(text, add_special_tokens=False)
        for k, input_file in (
            ("native", token("native", vocabulary().encode(text))),
            ("qwen", token("qwen", tok)),
            ("glyphs", ("input.eqg", "application/octet-stream", payload)),
            (
                "image",
                (
                    "input.png",
                    "image/png",
                    b64decode(initial["preview"], validate=True),
                ),
            ),
        ):
            if k == "image":
                tab.set_viewport_size(dict(width=390, height=844))
            _, row = ask(k, input_file, head, False)
            probes[k] = row
        flags["request"] = all(
            (r["requested"], r["answer"], r["stop"])
            == (checks[0]["requested"], checks[0]["answer"], checks[0]["stop"])
            for r in probes.values()
        )
        if flags["request"]:
            tab.locator(".drawing .actions button").nth(1).click()
            tab.wait_for_selector("#pageTag:visible")
            tab.set_viewport_size(dict(width=1230, height=1000))
            revisit = ordinary(tab, http, stream(initial["answer"]))
            flags["return"] = True
            probes["return"] = revisit
    start()
    probes["ordinary"] = ordinary(tab, http)
    flags["ordinary"] = probes["ordinary"]["cells"] > 0
    assert not errors
    tab.close()
    private = c.save(base / "checks.json", dict(rows=checks, probes=probes))
    eligible = summary["pairs"] >= 10 and summary["first_pair"] and all(flags.values())
    return dict(**summary, flags=flags, passed=eligible, ledger=private, arm=forms.arm)


def run(result, protocol):
    start = c.start()
    if RESULT.exists() or TARGET.exists():
        raise FileExistsError(TARGET)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    signed = c.read(score.RESULT, result)
    assert examples.TITLES == control.d.EXAMPLES and examples.TITLES[0] == "水"
    active = [k for k in ("auto", "explicit") if signed["criteria"][k]["candidate"]]
    original = c.read(score.z.SEALED, signed["freeze"])
    routes = c.read(score.z.a.DECISIONS, original["routing"])
    adapter = routes["writer"]["writer"]["adapter"]
    bindings = {
        **c.pins(CODE),
        str(score.RESULT): result,
        str(d.E / "browser.md"): protocol,
        str(
            reference_book.RECEIPT.relative_to(c.M.resolve().parents[1])
        ): reference_book.PRIOR,
    }
    c.verify(bindings)
    compared = {}
    gpu = {}
    if active:
        with TemporaryDirectory(dir=d.W) as folder:
            out = Path(folder) / "browser"
            out.mkdir()
            with api.open_reader(
                model="predict",
                device="0",
                books="expanded",
                replay=True,
                expected=adapter,
            ) as reader:
                begin = energy([0])
                tick = monotonic()
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(
                        headless=True,
                        args=["--disable-gpu", "--disable-background-networking"],
                    )
                    for key in active:
                        root = out / key
                        root.mkdir()
                        forms = form_answer.Forms.evaluate(reader, result, key)
                        with form_room.Room(0, forms) as server:
                            worker = Thread(target=server.serve_forever, daemon=True)
                            worker.start()
                            try:
                                compared[key] = exercise(browser, forms, server, root)
                            finally:
                                server.shutdown()
                                worker.join()
                        print(key, compared[key], flush=True)
                    version = browser.version
                    browser.close()
                torch.cuda.synchronize()
                end = energy([0])
                gpu = dict(
                    chromium=version,
                    initial=begin,
                    final=end,
                    board_j=score.z.a.device.difference(begin, end),
                    after_load_s=monotonic() - tick,
                    peak=torch.cuda.max_memory_allocated(),
                )
                assert gpu["peak"] < 19 * (1 << 30)
            c.verify(bindings)
            out.rename(TARGET)
    chosen = next((name for name in active if compared[name]["passed"]), None)
    receipt = dict(
        result=result,
        bindings=bindings,
        operations=compared,
        chosen=chosen,
        approved=bool(chosen),
        gpu=gpu,
        cost=c.cost(start),
    )
    print("visit", c.save(RESULT, receipt), chosen, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
