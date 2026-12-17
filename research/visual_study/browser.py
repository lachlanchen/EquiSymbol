"""Exercise both public inputs and visible model outputs through a loopback browser."""

from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Thread
import sys
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol import study
from equisymbol.visible_reply import Carrier
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

PUBLIC = study.EVIDENCE / "one-model/examples"
DOC = "星期三，小陈把明信片寄到了杭州。星期五，小林把画册送到了上海。"
QUESTION = "谁把明信片寄到了杭州？"


def fingerprint(item):
    return sha256(item).hexdigest()


def inspect(packet, joint):
    ink = b64decode(packet["packet"], validate=True)
    assert fingerprint(ink) == packet["sha256"] and len(ink) == packet["packet_bytes"]
    data = Carrier.receive(joint, ink)
    assert len(data.ink) == packet["count"] and packet["fingerprint"] == data.ink.fingerprint
    assert (
        list(data.addresses) == packet["symbols"]
        and [k.digest for k in data.ink.cells] == packet["order"]
    )
    assert data.corrections == packet["corrected"]
    return data


def check(server, dest):
    captures = {}
    calls = []
    failures = []
    uploads = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        version = browser.version
        try:
            tab = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
            tab.set_default_timeout(20000)
            tab.on("pageerror", lambda error: failures.append(str(error)))
            tab.on(
                "request",
                lambda r: failures.append("External request")
                if not r.url.startswith((server.url + "/", "data:", "blob:"))
                else None,
            )

            def take(task, fn):
                with tab.expect_response(
                    lambda got: got.url == server.url + "/page"
                    and got.request.post_data_json["op"] == task,
                    timeout=55000,
                ) as pending:
                    fn()
                reply = pending.value
                obj = reply.json()
                if not reply.ok:
                    raise ValueError(task, obj.get("error"))
                verified = {}
                for name, record in obj.get("streams", {}).items():
                    value = inspect(record, server.workspace.joint)
                    for mark in value.ink.cells:
                        shape = obj["shapes"][mark.digest]
                        raw = b64decode(shape["png"], validate=True)
                        assert Image.open(BytesIO(raw)).convert("RGBA").tobytes() == mark.rgba
                    verified[name] = dict(
                        count=record["count"],
                        fingerprint=record["fingerprint"],
                        packet=record["sha256"],
                        unknown=len(value.unidentified),
                    )
                calls.append(
                    dict(action=task, status=obj.get("status"), stop=obj.get("stop"), streams=verified)
                )
                print(task, [(k, v["count"]) for k, v in verified.items()], flush=True)
                return obj

            def settled():
                tab.locator("body:not(.busy)").wait_for(state="visible")
                assert not tab.is_visible("#warning"), tab.inner_text("#warning")
                assert not tab.is_visible("#error")
                assert tab.evaluate("()=>document.documentElement.scrollWidth<=innerWidth")
                assert not failures, failures

            def click(sel):
                tab.locator(sel).first.click()

            def snap(name):
                settled()
                tab.evaluate(
                    "()=>Promise.all(Array.from(document.images).filter(e=>e.getAttribute('src')).map(e=>e.decode()))"
                )
                blob = tab.screenshot(full_page=True, animations="disabled")
                captures[name] = dict(
                    sha256=fingerprint(blob), size=list(Image.open(BytesIO(blob)).size)
                )
                (dest / (name + ".png")).write_bytes(blob)

            def download(selector, s):
                with tab.expect_download() as transfer:
                    click(selector)
                raw = transfer.value.path().read_bytes()
                assert raw == b64decode(s["packet"]) and transfer.value.suggested_filename.endswith(
                    ".eqg"
                )
                return raw

            def material(kind, field=None, value=None):
                click("#open")
                click(f'#sources button[data-type="{kind}"]')
                if field is not None:
                    tab.fill("#paste", field)
                if value is not None:
                    tab.set_input_files("#file", value)
                out = take("load", lambda: click("#import"))
                settled()
                return out

            header = take("model", lambda: tab.goto(server.url + "/study"))
            tab.wait_for_selector("#model.ready")
            assert header == server.workspace.info
            snap("start")
            pictured = take("load", lambda: click("#example"))
            settled()
            assert pictured["boxes"] and pictured["camera"] == "lines"
            response = take("find", lambda: click("#submit"))
            assert response["streams"]["answer"]["count"] > 0
            snap("read")
            downloads = download("#saveReply", response["streams"]["answer"])
            click("#formats button[data-mode=observed]")
            assert download("#saveReply", response["streams"]["evidence"])
            click("#tabs button[data-view=working]")
            click("#flow [data-at='2']")
            snap("mark")
            click("#uploadMark")
            tab.set_input_files("#file", PUBLIC / "mark.png")
            revised = take("revise", lambda: click("#import"))
            settled()
            before = revised["streams"]["observed"]
            stream = revised["streams"]["page"]
            assert revised["changes"] == [2]
            assert before["fingerprint"] == pictured["streams"]["observed"]["fingerprint"]
            assert stream["order"][2] != pictured["streams"]["page"]["order"][2]
            assert any(i == 2 for i, j in stream["unlabelled"])
            transferred = download("#savePage", stream)
            snap("edited")
            back = take("revise", lambda: click("#restore"))
            assert back["streams"]["page"]["fingerprint"] == pictured["streams"]["page"]["fingerprint"]
            settled()
            for raw, expected in ((transferred, stream), (downloads, response["streams"]["answer"])):
                value = dict(name="trial.eqg", mimeType="application/octet-stream", buffer=raw)
                observed = material("packet", value=value)
                assert observed["streams"]["page"]["fingerprint"] == expected["fingerprint"]
                uploads.append(expected["sha256"])
            alone = material("mark", value=PUBLIC / "mark.png")
            assert alone["streams"]["page"]["count"] == 1
            direct = material("text", DOC)
            tab.fill("#query", QUESTION)
            reply = take("find", lambda: tab.press("#query", "Enter"))
            snap("chinese")
            tab.set_viewport_size(dict(width=393, height=850))
            snap("mobile")
            tab.set_viewport_size(dict(width=1440, height=1000))
            assert direct["streams"]["page"]["text"] == DOC
            opened = take("load", lambda: click("#reuse"))
            assert opened["streams"]["page"]["fingerprint"] == reply["streams"]["answer"]["fingerprint"]
            tokens = material("tokens", json.dumps(direct["streams"]["page"]["symbols"]))
            assert tokens["streams"]["page"]["fingerprint"] == direct["streams"]["page"]["fingerprint"]
            tab.fill("#query", QUESTION)
            copied = take("find", lambda: click("#submit"))
            settled()
            assert copied["streams"]["answer"] == reply["streams"]["answer"]
            tab.select_option("#method", "generate")
            take("generate", lambda: click("#submit"))
            settled()
            if header["composition"]:
                tab.select_option("#method", "compose")
                take("compose", lambda: click("#submit"))
                settled()
            take("close", lambda: click("#clear"))
            settled()
            if header["catalogue"] and header["kind"] == "phrase":
                tab.select_option("#method", "find")
                tab.fill("#query", "What is the origin of the word water?")
                with tab.expect_response(
                    lambda a: a.url == server.url + "/page"
                    and a.request.post_data_json["op"] == "lookup",
                    timeout=45000,
                ) as chosen:
                    out = take("find", lambda: click("#submit"))
                found = chosen.value.json()
                assert found["status"] == "ok"
                if header["long_rule"]:
                    assert out.get("windows")
                else:
                    assert out["status"] == "field_limit" and "answer" not in out["streams"]
                    assert "960" in tab.inner_text("#pending")
                assert found["streams"]["title"]["text"] == "water"
                for key in ("question", "title", "page"):
                    inspect(found["streams"][key], server.workspace.joint)
                settled()
                take("close", lambda: click("#clear"))
            tab.goto(server.url + "/")
            assert tab.locator(".desklink").get_attribute("href") == "/study"
            assert not failures, failures
        except BaseException:
            tab.screenshot(path=dest / "debug.png", full_page=True)
            raise
        finally:
            browser.close()
    return dict(
        browser=version, calls=calls, uploaded=uploads, screens=captures, network_errors=failures
    )


def main(path, *args):
    t = perf_counter()
    cg = cpu()
    dest = Path(path)
    dest.mkdir(parents=True, exist_ok=False)
    app = study.workspace(study.parser().parse_args(args))
    try:
        with study.Desk(app) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                status = check(server, dest)
                model = app.info.copy()
            finally:
                server.shutdown()
                thread.join()
    finally:
        app.close()
    files = [
        Path(__file__),
        Path(study.__file__),
        *study.UI.glob("*.*"),
        *(
            Path("equisymbol") / x
            for x in ("visible_reply.py", "point_page.py", "book_study.py", "lightbox.py")
        ),
    ]
    code = {str(x.resolve().relative_to(Path.cwd())): sha(x) for x in files}
    record = dest / "browser.json"
    write(record, dict(code=code, model=model, checks=status, cost=receipt(cg, t)))
    print("terminal", sha(record), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
