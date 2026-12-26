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

os.umask(0o077)
questions = [
    [
        "oracle",
        "illustrate",
        False,
        "original",
        "Show the oracle-bone drawing of 山 first, then its bronze inscription.",
    ],
    [
        "bronze",
        "illustrate",
        False,
        "original",
        "Show the bronze inscription of 山 first, then its oracle-bone drawing.",
    ],
    ["sun", "illustrate", False, "original", "请依次展示“日”的甲骨文和小篆原图。"],
    ["sun2", "illustrate", False, "original", "请依次展示“日”的小篆和甲骨文原图。"],
    [
        "horse",
        "illustrate",
        False,
        "original",
        "Quote the oracle-bone form of 馬 and then the bronze form, in this order.",
    ],
    [
        "horse2",
        "illustrate",
        False,
        "original",
        "Quote the bronze form of 馬 and then the oracle-bone form, in this order.",
    ],
    [
        "horse3",
        "illustrate",
        True,
        "original",
        "请先展示“馬”的甲骨文字形，然后写出读音，再展示金文字形。",
    ],
    [
        "horse4",
        "illustrate",
        True,
        "original",
        "请先展示“馬”的金文字形，然后写出读音，再展示甲骨文字形。",
    ],
    [
        "origin",
        "illustrate",
        True,
        "original",
        "For 'telephone', type the origin and quote the definition as an original strip.",
    ],
    [
        "origin2",
        "illustrate",
        True,
        "original",
        "For 'telephone', quote the origin as an original strip, and type the definition.",
    ],
    [
        "ordinary",
        "illustrate",
        False,
        "original",
        "Show the oracle bone and bronze forms of 山. Give one visible difference.",
    ],
    [
        "later",
        "ask",
        False,
        "original",
        "A library opens at 10:00 and closes at 18:00. How many hours is it open? Answer in one word.",
    ],
]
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


def trial(p, key, mode, shelf, arm, question):
    w = out / key
    w.mkdir()
    p.locator("#reset:enabled").click()
    wait(p)
    p.locator(f'[data-mode="{mode}"]').click()
    if not show(p):
        p.locator("#options").click()
    p.locator("#arm").select_option(arm)
    p.locator("#limit").fill("192")
    if shelf:
        assert p.locator("#shelf").is_checked()
    elif mode == "illustrate" and p.locator("#bookbox").is_visible():
        p.locator("#shelf").uncheck()
    trained = mode == "illustrate" and key != "ordinary"
    if trained:
        p.locator("#alphabet").check()
    else:
        assert not p.locator("#alphabet").is_checked()
    p.locator("#query").fill(question)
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
    assert answer["mode"] == mode
    if trained:
        assert (
            answer["arm"] == sys.argv[3].title()
            and answer["trace"]["alphabet"]["frame"] == sys.argv[3]
            and answer["trace"]["alphabet"]["limit"] == 96
        )
    else:
        assert answer["arm"] == arm and "alphabet" not in answer["trace"]
    p.screenshot(path=str(w / "view.png"), full_page=True)
    data = dict(
        question=question,
        shelf=shelf,
        mode=mode,
        arm=answer["arm"],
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
            if key == "oracle":
                p.locator(".inspect-marks").last.click()
                wait(p)
                p.locator("#query").fill(
                    "Which two marks are repeated? If both look different, answer different."
                )
                p.locator("#send:enabled").click()
                wait(p)
                assert len(responses) == 1 and responses.pop().ok
                again = json.loads(
                    p.evaluate("async () => await window.lastReading")
                    .strip()
                    .splitlines()[-1]
                )
                assert again["event"] == "done" and again["answer"]["arm"] == "observe"
                answer2 = reading.opaque(b64decode(again["answer"]["stream"]))
                assert answer2.cells[: len(selected)] == selected.cells
                (w / "next.json").write_text(json.dumps(again, ensure_ascii=False))
                data.update(restored=True)
                p.screenshot(path=str(w / "next.png"), full_page=True)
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
            if row[0] in ("sun", "horse", "horse3", "origin"):
                p.locator("#language").click()
            data[row[0]] = trial(p, *row)
            (out / "results.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2)
            )
        assert not issues
        p.close()
    finally:
        b.close()
