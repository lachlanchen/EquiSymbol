"""Real local workstation verification, including the UI and photographic ingress."""

from base64 import b64decode
from io import BytesIO
from threading import Thread
from time import monotonic
from zipfile import ZipFile
from PIL import Image
import os
import sys
from playwright.sync_api import sync_playwright

from equisymbol import field_desk, quoted_fields, language
from equisymbol.visual_dialogue import ink, reading
from research.inline_glyphs import choose
from research.visual_library import ledger
from research.visual_dialogue import common as c
from . import study as s


CASES = [
    ("fields", "请摘出「馬」的甲骨文原图和英文释义。"),
    ("fields", "Show the root and the definition of the word friendship."),
    ("ask", "A train leaves at noon and travels for two hours. When does it arrive?"),
]


def observed(path):
    with Image.open(BytesIO(path)) as im:
        return ink.visual_hash(im)


def replay(dest, reader, r):
    rows = choose.source(s.REQUESTS, "review")
    previous = s.read("write", r["bindings"][str(s.path("write"))])
    assert previous["requests"] == s.REQUESTS
    trials = []
    for pool in choose.DOMAINS:
        i = next(i for i, a in enumerate(rows) if a["pool"] == pool)
        group, part = divmod(i, 8)
        block = previous["blocks"][group]
        home = s.WRITTEN / ("%03d" % (8 * group))
        old = list(c.consume(home / "sequences.jsonl.gz", block["rows"]))[part]
        with ZipFile(c.check(home / "ink.zip", block["archive"])) as z:
            for ix in (0, 1):
                q = rows[i]["questions"][ix]
                x = old["turns"][ix]
                assert x["question"] == q["question"]
                shot = ledger.picture(q)
                a = reader.ask(shot)
                a.save(dest / (pool + str(ix)))
                d = a.report
                picked = x["methods"]["ink"]
                matched = dict(
                    pixels=observed(a.files["question.png"]) == q["question"],
                    heading=c.orjson.loads(c.orjson.dumps(d["point"])) == x["point"],
                )
                if picked is None:
                    matched.update(
                        page=d["status"] == x["verified_status"],
                        address=d["answer"] is None,
                        packet=a.eqg is None,
                        stop=d["stop"] == "abstain",
                    )
                else:
                    answer = picked["answer"]
                    item = d["answer"] or {}
                    parts = d.get("sheet", {}).get("entries", [])
                    slots = [v["digest"] for v in parts]
                    rgb = (
                        observed(a.files["reference.png"])
                        if "reference.png" in a.files
                        else None
                    )
                    matched.update(
                        page=picked["input"] == dict(rgb=rgb, slots=slots),
                        address=[v["action"] for v in answer["trace"]]
                        == [v["j"] for v in item.get("actions", [])],
                        packet=z.read(answer["flat"] + ".eqg")
                        == a.files.get("answer.eqg", a.files.get("empty.eqg")),
                        stop=answer["reason"] == a.stop,
                    )
                trial = dict(
                    pool=pool,
                    question=ix,
                    source=q["question"],
                    answer=c.digest(a.eqg) if a.eqg else None,
                    matched=matched,
                    seconds=d["seconds"],
                    stop=a.stop,
                )
                print("replay", trial, flush=True)
                trials.append(trial)
    return trials


def wait_for_ready(page):
    until = monotonic() + 60
    while monotonic() < until:
        if page.evaluate("typeof ui !== 'undefined' && ui.ready && !ui.busy"):
            return
        page.wait_for_timeout(40)
    raise TimeoutError("Local reading room did not become ready")


def exercise(room, dest):
    url = f"http://127.0.0.1:{room.server_port}/"
    records = []
    errors = []
    reused = False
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
            parts = page.evaluate("ui.model.components")
            assert parts["field_writer"] == 6590465 and parts["field_locator"] > 0
            for j, (op, text) in enumerate(CASES):
                page.locator(
                    '[data-mode="' + ("illustrate" if op == "fields" else "ask") + '"]'
                ).first.click()
                page.locator("#query").fill(text)
                count = page.evaluate("window.observedTurns.length")
                with page.expect_response(url + "turn") as response:
                    page.locator("#quote_fields" if op == "fields" else "#send").click()
                assert response.value.ok
                wait_for_ready(page)
                assert page.evaluate("window.observedTurns.length") == count + 1
                payload = page.evaluate(
                    "(i) => window.observedTurns[i]", count
                ).encode()
                c.install(dest / f"response-{j}.jsonl", lambda f: f.write(payload))
                last = c.orjson.loads(payload.splitlines()[-1])
                if last["event"] != "done":
                    raise RuntimeError(last.get("message", "request failed"))
                result = last["answer"]
                wait_for_ready(page)
                assert (result["mode"] == "fields") == (op == "fields")
                file = dest / f"example-{j}.png"
                page.screenshot(path=file, full_page=True)
                packet = (
                    b64decode(result["stream"], validate=True)
                    if result.get("stream")
                    else None
                )
                if packet:
                    assert len(reading.opaque(packet)) == result["size"]
                if op == "fields" and packet and not reused:
                    with page.expect_download() as dl:
                        page.get_by_text("EQG ↓", exact=True).last.click()
                    saved = dest / "answer.eqg"
                    dl.value.save_as(saved)
                    assert saved.read_bytes() == packet
                    val = language.Source.open(saved)
                    assert val.read().glyphs == reading.opaque(packet)
                    assert page.locator(".mark-origin").last.is_visible()
                    reused = True
                records.append(
                    dict(
                        op=op,
                        prompt=c.digest(text),
                        response=c.digest(payload),
                        image=c.sha(file),
                        packet=c.digest(packet) if packet else None,
                        seconds=result["seconds"],
                        size=result["size"],
                        stop=result["stop"],
                        complete=result["complete"],
                    )
                )
                print("browser", j, records[-1]["size"], result["stop"], flush=True)
            assert not errors, errors
            assert reused and records[-1]["size"] > 0
            return dict(
                browser=browser.version,
                records=records,
                downloaded=reused,
                components=parts,
            )
        finally:
            browser.close()


def main(pin):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    stamp = s.begin("desk", True)
    r = s.read("recount", pin)
    assert pin == quoted_fields.CLOSURE
    b = r["bindings"] | s.bind(
        s.A / "desk-protocol.md",
        s.path("recount"),
        s.R / "desk.py",
        *(
            c.M.parent / (x + ".py")
            for x in [
                "quoted_fields",
                "field_desk",
                "serve",
                "workbench",
                "language",
                "reading_table",
                "reading_recipes",
                "study_reader",
            ]
        ),
        *(
            c.M.parent / "ilm_ui" / k
            for k in ["reader.js", "index.html", "reading_tools.js"]
        ),
    )
    import torch

    # The shared Sightline lease sets the 94% limit on entry.
    assert not torch.cuda.is_initialized()
    dest = s.W / "desk"
    dest.mkdir(mode=0o700, exist_ok=False)
    t = monotonic()
    with field_desk.opened(["--shelf", "--device", "0", "--port", "0"]) as room:
        load = monotonic() - t
        print("resident", load, flush=True)
        reader = room.dispatch.__self__.reader
        tests = replay(dest, reader, r)
        thread = Thread(target=room.serve_forever, daemon=True)
        thread.start()
        try:
            browser = exercise(room, dest)
        finally:
            room.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()
        peak = torch.cuda.max_memory_allocated()
    passed = all(all(x["matched"].values()) for x in tests)
    s.publish(
        "desk",
        stamp,
        b,
        recount=pin,
        load_s=load,
        peak_bytes=peak,
        tests=tests,
        web=browser,
        passed=passed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
