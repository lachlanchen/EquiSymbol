"""Exercise the personal reader through its public controls, with one local owner."""

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright

from research import verify_serve as v
from research.glyph_page import browser as old
from . import study as s, write as w
from .study import c

CAPTURE = v.CAPTURE.replace(
    'kind==="passage"', 'kind==="passage"||kind==="detail"||kind==="named"'
)
ECHO = "Which animal do these drawings depict? Answer with just the English name."


def run(p, out, errors, assessment):
    q = p.locator
    ledger = {}

    def ready():
        q("#reset:enabled").wait_for()
        assert not errors, errors
        msg = q("#notice").inner_text()
        if msg:
            raise RuntimeError(msg)

    def reset():
        q("#reset:enabled").click()
        ready()
        assert not q("#sheet").is_visible()

    def issue(key, op, text=None, image=None):
        start = perf_counter()
        if image is not None:
            f, bits = old.input_kind(image, text)
            path = out / (key + Path(f).suffix)
            path.write_bytes(bits)
            q("#qfile").set_input_files(str(path.resolve()))
            q("#qattachment:visible").wait_for()
            ready()
        else:
            q("#query").fill(text)
        p.evaluate("window.lastReading=null;")
        if op == "send":
            q("#send:enabled").click()
        else:
            q(f'#read_detail[data-task="{op}"]:visible:enabled').click()
        ready()
        raw = p.evaluate("async ()=>await window.lastReading")
        info = json.loads(raw.strip().splitlines()[-1])
        assert info["event"] == "done"
        a = info["answer"]
        folder = out / key
        folder.mkdir()
        (folder / "http.jsonl").write_text(raw)
        record = dict(
            method=op,
            question=c.digest(text),
            input=image or "typed",
            stop=a["stop"],
            status=a.get("status"),
            reader=a["arm"],
            seconds=perf_counter() - start,
            complete=a["complete"],
            cells=a["size"],
        )
        if "stream" in a:
            buf = b64decode(a["stream"], validate=True)
            pix = b64decode(a["png"], validate=True)
            visible = old.reading.opaque(buf)
            assert visible.fingerprint == a["hash"] and len(visible) == a["size"]
            trace = a["trace"]
            if op == "named":
                assert trace["sheet"]["edition"] == "commons"
                trace = trace["answer"]
                assert [g.digest for g in visible.cells] == trace["cells"]
                q(".mark-origin").last.wait_for()
            if op == "detail":
                assert trace["page_budget"] == 2560 and a["arm"] == "ink"
            with Image.open(BytesIO(pix)) as im:
                assert old.print_run.recover(im, trace["boxes"]) == visible
            (folder / "answer.eqg").write_bytes(buf)
            (folder / "answer.png").write_bytes(pix)
            record.update(
                eqg=c.digest(buf),
                png=c.digest(pix),
                order=[g.digest for g in visible.cells] if op == "named" else None,
            )
        else:
            assert a["stop"] == "abstain" and not a["complete"] and op == "named"
        assert not errors
        assert p.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth + 1"
        )
        p.wait_for_timeout(320)
        p.screenshot(path=str(folder / "screen.png"), full_page=True)
        ledger[key] = record
        print(key, record["status"], record["cells"], a.get("text", ""), flush=True)
        return a

    ready()
    q('[data-mode="illustrate"]').click()
    first = issue("horse", "named", w.HORSE)
    if "stream" in first:
        assert (out / "horse/answer.eqg").read_bytes() == (
            w.OUTPUT / "horse/answer.eqg"
        ).read_bytes()
        q(".output button").filter(has_text="Use as source").last.click()
        q("#sheet:visible").wait_for()
        ready()
        if not q("#settings").is_visible():
            q("#options").click()
        q("#arm").select_option("original")
        if q("#autobook").is_visible():
            q("#autobook").uncheck()
        q("#options").click()
        issue("readback", "send", ECHO)
    for mode in ("image", "glyphs", "tokens"):
        reset()
        q('[data-mode="illustrate"]').click()
        issue(mode, "named", old.DRAW, mode)
    reset()
    p.set_viewport_size(dict(width=390, height=844))
    q('[data-mode="illustrate"]').click()
    issue("missing", "named", "请给我馬的战国字形。")
    p.set_viewport_size(dict(width=1390, height=978))
    reset()
    q('[data-mode="ask"]').click()
    q("#file").set_input_files(str(old.DOC.resolve()))
    q("#sheet:visible").wait_for()
    ready()
    issue("dense", "detail", old.CELL)
    return ledger


def main(pin, tag, port="8198"):
    if not tag.isalnum():
        raise ValueError("Use a fresh private destination")
    assessment = s.read("audit", pin)
    result = s.read("result", assessment["result"])
    root = s.W / tag
    root.mkdir(mode=0o700)
    errors = []
    start = perf_counter()
    with sync_playwright() as api:
        browser = api.chromium.launch(headless=True, args=["--disable-gpu"])
        p = browser.new_page(viewport=dict(width=1390, height=978), locale="en-US")
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_default_timeout(120000)
        p.add_init_script(CAPTURE)
        try:
            p.goto(f"http://127.0.0.1:{int(port)}/")
            p.locator("#device.ready").wait_for()
            ledger = run(p, root, errors, assessment)
            assert not errors
            if result["example"]["exact"]:
                assert ledger["horse"]["order"] == result["example"]["expected"]
        except Exception:
            p.screenshot(path=str(root / "interrupted.png"), full_page=True)
            raise
        finally:
            browser.close()
    files = {str(p.relative_to(root)): c.sha(p) for p in root.rglob("*") if p.is_file()}
    print(
        c.save(
            root / "check.json",
            dict(
                ledger=ledger,
                files=files,
                issues=errors,
                audit=pin,
                elapsed=perf_counter() - start,
                bindings=c.pins(
                    [
                        s.R / "client.py",
                        "research/verify_serve.py",
                        "research/glyph_page/browser.py",
                        "equisymbol/workbench.py",
                        "equisymbol/serve.py",
                        "equisymbol/ilm_ui/reading_tools.js",
                        "equisymbol/ilm_ui/reading_tools.css",
                        old.DOC,
                    ]
                ),
            ),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
