"""Try eleven interactive reading-table requests against an existing local reader."""

from base64 import b64decode
from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import os
from playwright.sync_api import sync_playwright
from PIL import Image
from io import BytesIO

from equisymbol.visual_dialogue import reading, print_run

from radial.stream_folio import png
from equisymbol.visual_dialogue import ink


def series():
    for tag, want, text in [
        (
            "times",
            False,
            "On Tuesday, the 15:10 ferry was cancelled. The next one leaves at 15:45. How many minutes later is that? Write just the number.",
        ),
        ("evolve", True, "请展示「馬」的甲骨文和金文，指出两个字形的一处相同之处。"),
        (
            "word",
            True,
            "How was the English word telescope formed? Please show its roots and explain them.",
        ),
        ("use", False, "Write one question containing the word telescope."),
        ("sentence", False, "请用「馬」造一个短句。"),
        (
            "explain",
            True,
            "Show the earliest and latest forms of 日 in this entry and describe one change you can see.",
        ),
        ("chinese", False, "把这句话译成英文：下一班车下午四点半从南门出发。"),
    ]:
        for kind in (
            ("text", "glyphs", "photo") if tag in ("times", "evolve") else ("text",)
        ):
            yield (tag + "-" + kind, kind, want, "original", text)


def main():
    os.umask(0o077)
    questions = list(series())
    out = Path(sys.argv[1])
    out.mkdir(mode=0o700)
    port = sys.argv[2]
    responses = []
    issues = []

    def watch(r):
        if not r.url.endswith("/turn") or r.request.method != "POST":
            return
        if json.loads(r.request.post_data)["op"] != "write":
            return
        responses.append(r)

    def show(p):
        return p.locator("#settings").is_visible()

    def wait(p):
        p.locator("#reset:enabled").wait_for()
        if text := p.locator("#notice").inner_text():
            raise RuntimeError(text)
        assert not issues, issues

    def trial(p, key, kind, want, arm, question):
        mode = "ask"
        w = out / key
        w.mkdir()
        p.locator("#reset:enabled").click()
        wait(p)
        p.locator(f'[data-mode="{mode}"]').click()
        if not show(p):
            p.locator("#options").click()
        p.locator("#arm").select_option(arm)
        p.locator("#limit").fill("192")
        assert (
            p.locator("#autobook").is_visible() and p.locator("#autobook").is_checked()
        )
        if kind == "text":
            p.locator("#query").fill(question)
        else:
            if kind == "glyphs":
                filename = "request.eqg"
                data = reading.take(question).assets()["glyphs.eqg"]
            else:
                filename = "request.png"
                data = png(ink.snapshot(question, serif=True, damage=7))
            (w / filename).write_bytes(data)
            p.locator("#qfile").set_input_files(str((w / filename).resolve()))
            p.locator("#qattachment").wait_for()
            wait(p)
        p.locator("#options").click()
        mark = time.monotonic()
        p.locator("#send:enabled").click()
        wait(p)
        elapsed = time.monotonic() - mark
        assert len(responses) == 1
        response = responses.pop()
        assert response.ok
        raw = p.evaluate("async () => await window.lastReading")
        r = json.loads(raw.strip().splitlines()[-1])
        assert r["event"] == "done"
        answer = r["answer"]
        action = answer["trace"]["reference_action"]
        carrier = b64decode(action["stream"])
        (w / "action.eqg").write_bytes(carrier)
        mark = reading.restore({"glyphs.eqg": carrier}).spelling()
        assert (
            (mark == "A")
            == (action["action"] == "book")
            == (answer["mode"] == "illustrate")
        )
        assert mark == action["letter"] and answer["arm"] == arm
        assert p.locator(".action-score").is_visible()
        mode = answer["mode"]
        p.screenshot(path=str(w / "view.png"), full_page=True)
        data = dict(
            question=question,
            kind=kind,
            correct_action=(want == (mark == "A")),
            chosen=action["action"],
            margin=action["margin"],
            mode=mode,
            arm=arm,
            elapsed=elapsed,
            status=answer.get("status", "ok"),
            stop=answer.get("stop"),
            complete=answer.get("complete"),
            text=answer.get("text"),
            records=len(raw.splitlines()),
        )
        if title := answer.get("title"):
            data["entry"] = title.get("text")
        (w / "turn.json").write_text(json.dumps(r, ensure_ascii=False))
        if "stream" in answer:
            b = b64decode(answer["stream"])
            (w / "answer.eqg").write_bytes(b)
            marks = reading.opaque(b)
            assert marks.fingerprint == answer["hash"]
            image = b64decode(answer["png"])
            (w / "answer.png").write_bytes(image)
            t = answer["trace"]
            if mode == "illustrate":
                t = t["answer"]
                (w / "paper.png").write_bytes(b64decode(answer["sheet"]))
            with Image.open(BytesIO(image)) as img:
                assert print_run.recover(img, t["boxes"]) == marks
            data.update(count=len(marks), response=sha256(b).hexdigest())
            if "drawings" in answer:
                g = b64decode(answer["drawings"])
                selected = reading.opaque(g)
                assert (
                    tuple(marks.cells[p["cell"]] for p in answer["aligned"])
                    == selected.cells
                )
                (w / "drawings.eqg").write_bytes(g)
                data.update(selected=len(selected), ink=sha256(g).hexdigest())
        print(
            key,
            data["status"],
            data["stop"],
            data.get("entry"),
            data.get("selected"),
            round(elapsed, 3),
            flush=True,
        )
        return data

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            p = b.new_page(locale="en-US", viewport=dict(width=1400, height=980))
            p.set_default_timeout(180000)
            p.on("pageerror", lambda e: issues.append(str(e)))
            p.add_init_script("""(() => {
              const fetch = window.fetch.bind(window);
              window.fetch=async (path,opts) => {
                const response=await fetch(path,opts);
                if (path==="/turn" && JSON.parse(opts.body).op==="write")
                  window.lastReading=response.clone().text();
                return response;
              }
            })();""")
            p.on("response", watch)
            p.goto("http://127.0.0.1:" + port + "/")
            p.locator("#device.ready").wait_for()
            print("online", flush=True)
            data = {}
            for row in questions:
                if row[0] in (
                    "evolve-text",
                    "word-text",
                    "sentence-text",
                    "explain-text",
                    "chinese-text",
                ):
                    p.locator("#language").click()
                data[row[0]] = trial(p, *row)
                (out / "results.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=2)
                )
            assert not issues
            p.close()
        finally:
            b.close()


if __name__ == "__main__":
    main()
