"""Use the local browser to verify every path to the optional dictionary."""

from base64 import b64decode
from threading import Thread
from time import monotonic
from pathlib import Path
import os
import socket
import sys

from playwright.sync_api import sync_playwright
from radial.stream_folio import png
from equisymbol import field_desk
from equisymbol.visual_dialogue import ink, reading
from research.field_alphabet.desk import wait_for_ready
from . import study as s
from .study import c


SAMPLE = [
    (
        "tram",
        "ordinary",
        "A tram was due at 16:20 but arrived at 16:45. How many minutes late was it? Answer with the number only.",
    ),
    ("sign", "book", "请展示「河」的两个古代字形，再说一处你看到的变化。"),
    (
        "word",
        "book",
        "What are the roots of the English word microscope? Show their meanings from the entry.",
    ),
]
MISSING = (
    "Show the etymology and roots of the word zebravoluphony from its dictionary entry."
)


def action_of(answer):
    z = answer["trace"].get("reference_action")
    if z is None:
        return {}
    packet = b64decode(z["stream"], validate=True)
    letter = reading.restore({"glyphs.eqg": packet}).spelling()
    a, b = z["book_first"]
    d, e = z["book_last"]
    margin = ((a - b) - (d - e)) / 2
    assert margin == z["margin"]
    assert z["letter"] == letter == ("A" if margin > 0 else "B")
    assert (
        (letter == "A") == (z["action"] == "book") == (answer["mode"] == "illustrate")
    )
    return {k: v for k, v in z.items() if k != "stream"} | dict(digest=c.digest(packet))


def attach(page, path, where="qfile"):
    count = page.evaluate("window.observedTurns.length")
    page.locator("#" + where).set_input_files(str(path.resolve()))
    page.wait_for_function("(n)=>window.observedTurns.length>n", arg=count)
    wait_for_ready(page)
    assert page.evaluate("!!ui.question" if where == "qfile" else "!!ui.source")


def run_one(page, dest, i, name, content, want, kind):
    d = dest / f"{i:02d}-{name}-{kind}"
    d.mkdir()

    def options(selected):
        if page.locator("#settings").is_visible() != selected:
            page.locator("#options").click()

    if kind != "history":
        n = page.evaluate("window.observedTurns.length")
        page.locator("#reset:enabled").click()
        page.wait_for_function("(n)=>window.observedTurns.length>n", arg=n)
        wait_for_ready(page)
        page.locator(
            '[data-mode="' + ("illustrate" if kind == "explicit" else "ask") + '"]'
        ).first.click()
    options(True)
    assert page.locator("#arm").input_value() == "original"
    page.locator("#limit").fill("192")
    if kind == "history":
        assert page.locator("#follow").is_checked()
    elif kind == "page":
        path = d / "notice.png"
        path.write_bytes(
            png(
                ink.snapshot(
                    "On Monday the concert will begin at 18:25 in the Blue Room.",
                    serif=True,
                )
            )
        )
        attach(page, path, "file")
    elif kind == "explicit":
        page.locator("#shelf").check()
    else:
        assert (
            page.locator("#autobook").is_visible()
            and page.locator("#autobook").is_checked()
        )
        if kind == "disabled":
            page.locator("#autobook").uncheck()
    if kind in ("glyphs", "photo"):
        if kind == "photo":
            data = png(ink.snapshot(content, serif=True, damage=7))
            path = d / "request.png"
        else:
            data = reading.take(content).assets()["glyphs.eqg"]
            path = d / "request.eqg"
        path.write_bytes(data)
        attach(page, path)
    else:
        page.locator("#query").fill(content)
    expected = kind not in ("history", "page", "disabled", "explicit")
    assert page.evaluate("openAutomatically()") == expected
    options(False)
    count = page.evaluate("window.observedTurns.length")
    page.locator("#send:enabled").click()
    page.wait_for_function("(n)=>window.observedTurns.length>n", arg=count)
    wait_for_ready(page)
    assert page.evaluate("window.observedTurns.length") == count + 1
    data = page.evaluate("(n)=>window.observedTurns[n]", count).encode()
    (d / "reply.jsonl").write_bytes(data)
    last = c.orjson.loads(data.splitlines()[-1])
    if last["event"] != "done":
        raise RuntimeError(last.get("message", "No final answer"))
    answer = last["answer"]
    action = action_of(answer)
    assert bool(action) == expected
    if action:
        label = page.locator(".action-score").last.inner_text()
        page.locator(".action-score").last.wait_for()
        assert all(w in label for w in ("Book first", "Book last", "Margin"))
        expected_values = [
            *action["book_first"],
            *action["book_last"],
            action["margin"],
        ]
        # Match the same fixed-point display used by the client.
        displayed = page.evaluate(
            "(scores)=>scores.map(x=>x.toFixed(2))", expected_values
        )
        assert displayed[0] + " / " + displayed[1] in label
        assert displayed[2] + " / " + displayed[3] in label
        assert "Margin " + displayed[4] in label
    payload = answer.get("stream")
    raw = b64decode(payload, validate=True) if payload else b""
    if raw:
        assert len(reading.opaque(raw)) == answer["size"]
        (d / "reply.eqg").write_bytes(raw)
    else:
        assert answer["mode"] == "illustrate" and answer["status"] != "opened"
        assert page.locator(".problem").last.inner_text()
    image = d / "display.png"
    page.screenshot(path=image, full_page=True)
    rec = dict(
        tag=name,
        kind=kind,
        prompt=c.digest(content),
        expected=want,
        decision=action,
        mode=answer["mode"],
        action_hit=action["action"] == want if want and action else None,
        stop=answer.get("stop"),
        size=answer.get("size", 0),
        status=answer.get("status"),
        seconds=answer["seconds"],
        response=c.sha(d / "reply.jsonl"),
        view=c.sha(image),
        glyphs=c.digest(raw) if raw else None,
    )
    print(i, name, kind, action.get("action"), rec["stop"], rec["status"], flush=True)
    (d / "record.json").write_bytes(c.orjson.dumps(rec))
    return rec


def exercise(room, dest):
    url = f"http://127.0.0.1:{room.server_port}/"
    records = []
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            context = browser.new_context(
                viewport={"width": 1260, "height": 920},
                locale="en-US",
                accept_downloads=True,
            )
            context.route(
                "**/*",
                lambda r: r.continue_() if r.request.url.startswith(url) else r.abort(),
            )
            # CDP's response cache can evict streamed responses. Copy bytes
            # in the client as they arrive and leave its original stream intact.
            context.add_init_script("""
                const nativeFetch = window.fetch.bind(window);
                window.observedTurns = [];
                window.fetch = async function(...args) {
                  const r = await nativeFetch(...args);
                  if (new URL(r.url).pathname === "/turn") {
                    window.observedTurns.push(r.clone().text());
                  }
                  return r;
                };
            """)
            page = context.new_page()
            page.set_default_timeout(120000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            wait_for_ready(page)

            assert page.evaluate("ui.model.autobook")

            def ask(name, question, want, kind):
                records.append(
                    run_one(page, dest, len(records), name, question, want, kind)
                )

            history = False
            for label, want, question in SAMPLE:
                for kind in ("text", "glyphs", "photo"):
                    ask(label, question, want, kind)
                    if (
                        label == "tram"
                        and kind == "text"
                        and page.evaluate("!!ui.follow")
                    ):
                        ask("follow", "What was the scheduled time?", None, "history")
                        history = True
            ask("missing", MISSING, "book", "text")
            ask("missing", MISSING, None, "explicit")
            ask("notice", "What time does the concert start?", None, "page")
            ask("manual", SAMPLE[1][2], None, "disabled")
            assert not errors, errors
            matches = [r for r in records if r["decision"]]
            assert len(matches) == 10
            return dict(
                chromium=browser.version,
                history=history,
                records=records,
                correct=sum(r["action_hit"] for r in matches),
            )
        finally:
            browser.close()


def main(pin):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    stamp = s.begin("browser", True)
    result = s.read("recount", pin)
    source = Path("equisymbol")
    bound = result["bindings"] | s.bind(
        s.path("recount"),
        s.A / "browser-protocol.md",
        s.R / "browser.py",
        s.MODULE,
        "research/field_alphabet/desk.py",
        *(
            source / (x + ".py")
            for x in (
                "field_desk",
                "workbench",
                "reading_table",
                "quoted_fields",
                "reading_desk",
                "study_reader",
                "serve",
            )
        ),
        *(
            source / "ilm_ui" / k
            for k in ("reader.js", "index.html", "spacing.js", "reading_tools.js")
        ),
    )
    import torch

    assert not torch.cuda.is_initialized()
    dest = s.W / "browser"
    dest.mkdir(mode=0o700, exist_ok=False)
    start = monotonic()
    with field_desk.opened(
        ["--auto", "--shelf", "--device", "0", "--port", "0"]
    ) as room:
        restore = monotonic() - start
        port = room.server_port
        thread = Thread(target=room.serve_forever, daemon=True)
        thread.start()
        try:
            web = exercise(room, dest)
        finally:
            room.shutdown()
            thread.join(timeout=4)
            assert not thread.is_alive()
        peak = torch.cuda.max_memory_allocated()
    with socket.socket() as z:
        z.settimeout(1)
        assert z.connect_ex(("127.0.0.1", port)) != 0
    s.publish(
        "browser",
        stamp,
        bound,
        recount=pin,
        eligible=result["eligible"],
        load_seconds=restore,
        peak_bytes=peak,
        port_closed=True,
        **web,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
