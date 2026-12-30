"""Exercise deterministic browser transport with an archived, real emitted packet.

No service opens a port. This checks user interface behavior only. The live
application has a separate integration run.
"""

from base64 import b64encode
from hashlib import sha256
from zipfile import ZipFile
import json
from urllib.parse import urlsplit
import gzip
from pathlib import Path
import os
from playwright.sync_api import sync_playwright

BASE = Path("evidence/stream-v1/printed-lines")
LOCAL = Path(".local/stream-v1/printed-lines")
SITE = Path("equisymbol/document_eye")
ROOT = "http://127.0.0.1:8269"
PIN = "3bf26ce55e9a58f480750b6b266ebd7e245098e3709c2468de716ce8704fb996"


def load(path, digest):
    blob = path.read_bytes()
    assert sha256(blob).hexdigest() == digest
    return blob


def fixture():
    doc = json.loads(load(BASE / "whole.json", PIN))
    data = load(LOCAL / "whole.jsonl.gz", doc["files"]["whole.jsonl.gz"])
    ledger = gzip.decompress(data).splitlines()
    photos = [json.loads(ledger[i]) for i in (1, 5)]
    result = []
    with ZipFile(LOCAL / "whole.zip") as archive:
        for entry in photos:
            rec = entry["record"]
            assert rec and rec["question"]["photo"] and rec["reply"]
            files = {name: archive.read(key) for name, key in rec["hashes"].items()}
            for n, buf in files.items():
                assert sha256(buf).hexdigest() == rec["hashes"][n]
            result.append((entry, files, archive.read(entry["question"])))
    return result


def packet(tag, data):
    entry, files, _ = data
    return dict(
        record=entry["record"],
        files={name: b64encode(blob).decode() for name, blob in files.items()},
        reused=tag > 0,
        continuation=("%064x" % (tag + 1)),
        seconds=300,
        processing=dict(open_s=0.0, query_s=entry["seconds"]),
    )


def main():
    os.umask(0o077)
    folder = LOCAL / "interface-test"
    folder.mkdir(mode=0o700, exist_ok=True)
    examples = fixture()
    ref = examples[0][0]["record"]
    data = dict(
        papers=dict(reader=ref["reader"], index=ref["model"], writer=False),
        about=dict(writer=False),
        books=[],
    )
    routes = {
        "/papers": ("papers.html", "text/html"),
        "/papers.js": ("papers.js", "text/javascript"),
        "/papers.css": ("papers.css", "text/css"),
    }
    issues = []
    with sync_playwright() as api:
        browser = api.chromium.launch(headless=True)
        for name, w, h, lang in (
            ("desk", 1420, 980, "en-US"),
            ("mobile", 390, 844, "zh-CN"),
            ("compact", 320, 700, "en-US"),
        ):
            tab = browser.new_page(
                viewport={"width": w, "height": h}, locale=lang, accept_downloads=True
            )
            tab.set_default_timeout(60000)
            tab.on("pageerror", lambda exc: issues.append(str(exc)))
            tab.on(
                "console",
                lambda m: issues.append(m.text) if m.type == "error" else None,
            )
            requests = []

            def stub(route):
                req = route.request
                if not req.url.startswith(ROOT + "/"):
                    if req.url.startswith(("blob:", "data:")):
                        return route.continue_()
                    issues.append("external request")
                    return route.abort()
                path = urlsplit(req.url).path
                if path in routes:
                    fname, mime = routes[path]
                    return route.fulfill(
                        body=(SITE / fname).read_bytes(),
                        content_type=mime + "; charset=utf-8",
                        headers={
                            "Content-Security-Policy": "default-src 'self'; base-uri 'none'; object-src 'none'; form-action 'none'; img-src 'self' data: blob:; frame-ancestors 'none'"
                        },
                    )
                if path == "/room":
                    return route.fulfill(json=data)
                if path == "/forget":
                    return route.fulfill(json={})
                if path == "/read":
                    j = len(requests)
                    request = req.post_data_json
                    requests.append(request)
                    assert (
                        request["room"] == "papers"
                        and request["question"]["value"]
                        == b64encode(examples[j % 2][2]).decode()
                    )
                    if j:
                        assert "continuation" in request and "page" not in request
                    reply = packet(j, examples[j % 2])
                    if j == 2:
                        reply["record"]["hashes"]["answer.eqg"] = "0" * 64
                    served = folder / "read.json"
                    served.write_text(json.dumps(reply))
                    return route.fulfill(
                        path=served.resolve(), content_type="application/json"
                    )
                return route.abort()

            tab.route("**/*", stub)
            assert tab.goto(ROOT + "/papers").ok
            tab.locator("#read:enabled").wait_for()

            def within():
                v = tab.evaluate(
                    "Math.max(document.body.scrollWidth,document.documentElement.scrollWidth) - window.innerWidth"
                )
                assert v <= 1, (name, v)

            within()
            tab.screenshot(path=folder / (name + "-start.png"))
            tab.select_option("#srcMode", "text")
            tab.fill("#source", "Local replay of two archived paper questions")
            tab.select_option("#qMode", "file")
            for i in range(3):
                tab.set_input_files(
                    "#qFile",
                    dict(
                        name="query.png",
                        buffer=examples[i % 2][2],
                        mimeType="image/png",
                    ),
                )
                tab.click("#read")
                tab.locator("#read:enabled").wait_for()
                if i == 2:
                    assert tab.is_visible("#alert") and not tab.is_visible("#output")
                    break
                assert not tab.is_visible("#alert"), tab.locator(
                    "#alert"
                ).text_content()
                tab.wait_for_function(
                    "Array.from(document.images).every(v=>v.complete && v.naturalWidth>0)"
                )
                assert tab.locator(".result").count() == 5
                within()
                answer = examples[i][0]["record"]["reply"]
                assert (
                    tab.locator(".answer p").first.text_content()
                    == answer["proposed"]["text"]
                )
                assert (
                    tab.locator("#observed")
                    .text_content()
                    .endswith(examples[i][0]["record"]["question"]["text"])
                )
                tab.screenshot(path=folder / (name + "-" + str(i) + ".png"))
                tab.locator(".answer details").last.locator("summary").click()
                with tab.expect_download() as action:
                    tab.locator('[download="answer.eqg"]').click()
                assert action.value.path().read_bytes() == examples[i][1]["answer.eqg"]
                tab.click("#lang")
                within()
            tab.click("#clear")
            tab.locator("#read:enabled").wait_for()
            assert not tab.locator("#source").input_value()
            assert len(requests) == 3 and not issues, issues[:2]
            tab.close()
            (folder / "read.json").unlink(missing_ok=True)
            print(name, "loaded, reused, downloaded and rejected damage")
            # The deliberately damaged copy belongs to this viewport alone.
            examples = fixture()
        browser.close()


if __name__ == "__main__":
    main()
