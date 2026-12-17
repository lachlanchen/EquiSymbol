"""Verify actual local browser answers, source marks and edits.

Examples are published functional checks. Never select examples on correctness.
Run on loopback. No saved model, browser profile or remote request.
"""

from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from equisymbol import lightbox, visual_workspace as w
from radial.stream_folio import png
from radial.ilm.tokens import vocabulary

EXAMPLES = Path("evidence/stream-v1/one-model/examples")
QUESTIONS = (
    "Where did Mia find the notebook?",
    "谁把明信片寄到了杭州？",
    "Who wore a coat?",
    "What color was the coat?",
)


def digest(blob):
    return sha256(blob).hexdigest()


def verified(data, row):
    total = 0
    for label, s in data.get("files", {}).items():
        raw = b64decode(s["data"], validate=True)
        assert digest(raw) == s["sha256"]
        if label.endswith(".png"):
            with Image.open(BytesIO(raw)) as im:
                im.verify()
    for k in ("source", "answer", "filled"):
        a = row.get(k, {})
        if a.get("count"):
            decoded = w.Folio.join(b64decode(data["files"][f]["data"]) for f in a["frames"])
            assert decoded.fingerprint == a["fingerprint"] and len(decoded) == a["count"]
            total += len(decoded)
    if row.get("spelling", {}).get("field"):
        s = row["spelling"]
        assert list(w.codes.decode(b64decode(data["files"][s["field"]]["data"])).ids) == s["tokens"]
    return total


def browser(server, folder):
    errors = []
    requests = []
    answers = []
    captures = {}
    observed = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=["--disable-gpu", "--disable-background-networking"])
        version = b.version
        try:
            p = b.new_page(viewport=dict(width=1440, height=980), accept_downloads=True)
            p.set_default_timeout(30000)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on(
                "request",
                lambda req: errors.append("External request")
                if not req.url.startswith(server.url + "/")
                else None,
            )

            def action(callback):
                with p.expect_response(lambda r: r.url == server.url + "/page", timeout=35000) as ready:
                    callback()
                response = ready.value
                req = response.request.post_data_json
                d = response.json()
                assert response.ok, (req["op"], d.get("error"))
                requests.append(req["op"])
                return d

            def finished():
                p.locator("#waiting").wait_for(state="hidden")
                assert not p.locator("#error").is_visible(), p.locator("#error").inner_text()
                assert p.locator("body").evaluate("e=>e.scrollWidth<=innerWidth")

            def capture(key):
                finished()
                p.evaluate(
                    "()=>Promise.all(Array.from(document.images).filter(m=>m.getAttribute('src')).map(m=>m.decode()))"
                )
                raw = p.screenshot(full_page=True, animations="disabled")
                with Image.open(BytesIO(raw)) as im:
                    size = im.size
                (folder / (key + ".png")).write_bytes(raw)
                captures[key] = dict(sha256=digest(raw), size=size)

            def ask(question, *, mode="read"):
                p.locator(f'[data-action="{mode}"]').click()
                p.locator("#prompt").fill(question)
                d = action(lambda: p.locator("#send").click())
                finished()
                row = d["reply"]
                n = verified(d, row)
                if row.get("spelling"):
                    view = "".join(c if c is not None else "□" for c in row["spelling"]["letters"])
                    assert p.locator("#answer h1").text_content() == view
                else:
                    assert not p.locator("#answer h1").count()
                if row.get("answer", {}).get("count"):
                    shown = p.locator("#answer .ink img").first.get_attribute("src")
                    assert shown.split(",", 1)[1] == d["files"][row["answer"]["preview"]]["data"]
                native = server.workspace.state.page
                if mode == "read":
                    again = native.ask(question)
                    assert again["stop"] == row["stop"] and again["status"] == row["status"]
                    if again["status"] == "ok":
                        for k in ("probability", "start", "end"):
                            assert again[k] == row[k]
                        assert again["visual"].fingerprint == row["answer"]["fingerprint"]
                        assert again["original"].fingerprint == row["source"]["fingerprint"]
                        assert p.locator("#marks .active").count() == row["end"] - row["start"]
                answers.append(dict(question=question, mode=mode, marks_verified=n, reply=row))
                return row

            p.goto(server.url + "/?sample=empty")
            finished()
            for i, demo in enumerate(("letter", "river", "coat")):
                opened = action(lambda: p.locator(f'[data-demo="{demo}"]').click())
                finished()
                item = opened["page"][0]
                assert p.locator("#marks button").count() == opened["length"]
                observed[demo] = dict(
                    length=opened["length"],
                    camera=opened["camera"],
                    original=item["observed"]["fingerprint"],
                    working=item["working"]["fingerprint"],
                )
                ask(QUESTIONS[i])
                capture(demo)
            before = ask(QUESTIONS[3])
            p.locator("#spell").uncheck()
            blank = ask(QUESTIONS[3])
            assert "spelling" not in blank and blank == {
                k: v for k, v in before.items() if k != "spelling"
            }
            p.locator("#spell").check()
            p.locator("#marks button").first.click()
            p.locator("#inspector").wait_for(state="visible")
            change = action(lambda: p.locator("#insert").set_input_files(EXAMPLES / "mark.png"))
            finished()
            h = change["page"][0]
            assert h["observed"] == item["observed"] and h["working"] != item["working"]
            assert change["changes"] == [0] and h["boxes"] == item["boxes"]
            assert p.locator("#inspector").is_visible()
            actual = server.workspace.state.page.slice(0, 1).cells[0]
            with Image.open(EXAMPLES / "mark.png") as im:
                assert actual.rgba == im.convert("RGBA").tobytes()
            assert p.locator("#proposal").get_attribute("src").split(",", 1)[1] == w.encoded(
                png(actual.original())
            )
            changed = ask(QUESTIONS[3])
            capture("anonymous")
            reset = action(lambda: p.locator("#undo").click())
            finished()
            assert reset["page"] == opened["page"]
            assert ask(QUESTIONS[3]) == before
            p.set_viewport_size(dict(width=390, height=844))
            capture("mobile")
            p.set_viewport_size(dict(width=1440, height=980))
            p.locator("#done").click()
            drawn = ask(QUESTIONS[2], mode="write")
            if drawn.get("answer", {}).get("count"):
                loaded = action(
                    lambda: p.locator("#answer")
                    .get_by_role("button", name="Open these marks as a new page")
                    .click()
                )
                finished()
                assert loaded["length"] == drawn["answer"]["count"]
                assert loaded["page"][0]["observed"]["fingerprint"] == drawn["answer"]["fingerprint"]
            p.locator("#add").click()
            p.locator("#encoding").select_option("tokens")
            p.locator("#passage").fill(json.dumps(vocabulary().encode("Mia lives here.")))
            from_tokens = action(lambda: p.locator("#load button").click())
            finished()
            assert from_tokens["length"] == len("Mia lives here.")
            action(lambda: p.locator("#discard").click())
            finished()
            assert server.workspace.state is None
            assert not errors, errors
        finally:
            b.close()
    return dict(
        version=version,
        pages=observed,
        operations=requests,
        replies=answers,
        screens=captures,
        colour_changed=changed != before,
        external_requests=0,
        errors=errors,
    )


def main(path, model, out):
    t = perf_counter()
    torch.set_num_threads(1)
    if not __debug__ or torch.cuda.is_initialized():
        raise ValueError("Use a checked CPU process")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    workspace = w.open_model(path, model)
    with lightbox.Local(workspace, examples=EXAMPLES) as srv:
        worker = Thread(target=srv.serve_forever, kwargs=dict(poll_interval=0.05))
        worker.start()
        try:
            b = browser(srv, folder)
        finally:
            srv.shutdown()
            worker.join()
    assert not torch.cuda.is_initialized()
    sources = [
        Path(__file__),
        Path(w.__file__),
        Path(lightbox.__file__),
        *sorted(lightbox.UI.iterdir()),
        EXAMPLES / "print.png",
        EXAMPLES / "mark.png",
    ]
    report = folder / "browser.json"
    info = dict(
        model=workspace.info,
        files={str(k.resolve().relative_to(Path.cwd())): digest(k.read_bytes()) for k in sources},
        browser=b,
        seconds=perf_counter() - t,
    )
    with report.open("x") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("browser", len(b["replies"]), len(b["screens"]), digest(report.read_bytes()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
