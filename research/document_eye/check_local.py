"""Rehearse the public instructions against real weights and the local launcher.

The browser check expects an already open ilm-page --shelf on loopback.
It never starts a second reader. Run the command-line check separately.
"""

import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright

from . import examples as x
from .study import c

ARTICLE = Path("paper/visual-language/nature.pdf")
PRINT = "8b4ed72ba521c63ba300884c89a89acd3591a68d73377a6b7888eaaf26d6fc6b"
# Page numbers are one-based PDF ordinals.
QUESTIONS = (
    (
        "What is the title of the paper?",
        "Reading and predicting the shapes of words on a single graphics card",
        1,
    ),
    (
        "How many seconds did 15,042 updates take on one RTX 4090 D? Give just the number.",
        "459.8",
        4,
    ),
    ("How many English question presentations were there?", "160,422", 4),
)
ROOT = "http://127.0.0.1:8269/"
NOTICE = x.DESK / "sources" / "notice.png"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_api(tmp):
    from equisymbol.document_eye.session import open_reader
    from .browser import packet, quoted
    import torch

    torch.set_num_threads(1)
    with open_reader() as reader:
        page = reader.page(NOTICE)
        one = reader.ask(x.SCHEDULE[0], page=page)
        one.save(tmp / "time")
        two = reader.ask(x.SCHEDULE[2], page=page)
        two.save(tmp / "teacher")
        saved = reader.page(tmp / "time/source.eqg")
        again = reader.ask(tmp / "time/question.eqg", page=saved)
        results = []
        for sample in (one, two):
            data = sample.record["evidence"]
            proof = quoted(NOTICE, data, sample.files)
            results.append(dict(**proof, text=data["readback"], stop=data["stop"]))
        assert (
            packet(one.files["source.eqg"]).fingerprint
            == packet(again.files["source.eqg"]).fingerprint
        )
        assert (
            packet(one.files["question.eqg"]).fingerprint
            == packet(again.files["question.eqg"]).fingerprint
        )
        return dict(
            original=results,
            reopened=again.record["evidence"]["readback"],
            same_source=True,
            same_question=True,
            same_boxes=one.record["evidence"]["boxes"]
            == again.record["evidence"]["boxes"],
            release=reader.eye.stamp,
        )


def cli_call(work, key, *args):
    root = work / key
    before = perf_counter()
    raw = subprocess.check_output(
        [sys.executable, "-m", "equisymbol.document_eye", *args, "--out", str(root)],
        timeout=480,
    )
    elapsed = perf_counter() - before
    summary = json.loads(raw)
    record = json.loads((root / "reading.json").read_bytes())
    for name, expected in record["sha256"].items():
        assert digest(root / name) == expected
    assert record["mode"] == summary["mode"] == "extract"
    assert record["evidence"]["readback"] == summary["evidence"]["readback"]
    return dict(seconds=elapsed, record=record)


def check_commands(tmp):
    notice = cli_call(tmp, "one", "--page-file", NOTICE, "--question", x.SCHEDULE[0])
    saved = tmp / "book.eqbook"
    before = []
    index = first = None
    for i, (question, expected, page) in enumerate(QUESTIONS):
        if i:
            assert saved.exists() and digest(saved) == index
        reply = cli_call(
            tmp,
            "multi-" + str(i),
            "--page-file",
            ARTICLE,
            "--book-index",
            saved,
            "--question",
            question,
        )
        record = reply["record"]
        if i == 0:
            index = digest(saved)
            first = saved.stat().st_mtime_ns
        assert saved.stat().st_mtime_ns == first and digest(saved) == index
        meta = record["volume"]
        assert meta["pages"] == len(meta["order"]) == 16
        before.append(
            dict(
                question=question,
                reference=expected,
                page=page,
                seconds=reply["seconds"],
                selected=meta["selected"],
                order=meta["order"],
                method=meta["method"],
                answer=record["evidence"]["readback"],
                stop=record["evidence"]["stop"],
                sha256=record["sha256"],
            )
        )
    api = check_api(tmp)
    assert api["original"][0]["text"] == notice["record"]["evidence"]["readback"]
    return dict(
        cli=before,
        index=index,
        bytes=saved.stat().st_size,
        reused=2,
        notice_seconds=notice["seconds"],
        python=api,
    )


def check_browser(tmp, out):
    from .browser import packet, score, quoted, download, screen, submit
    from equisymbol.document_eye.library import photos

    issues = []
    cases = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
            ],
        )
        try:
            tab = browser.new_page(
                viewport={"width": 1450, "height": 940},
                locale="en-US",
                accept_downloads=True,
            )
            tab.set_default_timeout(60000)
            tab.on("pageerror", lambda exc: issues.append(str(exc)))
            tab.on(
                "request",
                lambda r: None
                if r.url.startswith((ROOT, "data:", "blob:"))
                else issues.append("external request"),
            )
            assert tab.goto(ROOT).ok
            tab.locator("#controls:not([disabled])").wait_for(state="attached")
            model = tab.request.get(ROOT + "model").json()
            assert model["writer"] and model["shelf"]
            tab.locator("#pageFile").set_input_files(ARTICLE)
            tab.locator("#reuse").check()
            for i, (question, expected, page) in enumerate(QUESTIONS):
                tab.locator("#questionInput").fill(question)
                tab.locator("#mode").select_option("wide")
                with tab.expect_response(
                    lambda r: r.url == ROOT + "book", timeout=300000
                ) as task:
                    tab.locator("#submit").click()
                result = task.value.json()
                assert task.value.ok, result.get("error")
                assert result["observation_reused"] == bool(i)
                tab.locator("#controls:not([disabled])").wait_for(state="attached")
                tab.locator("#results").wait_for(state="visible")
                record = result["record"]
                vol = record["volume"]
                assert vol["pages"] == len(vol["order"]) == 16
                assets = {
                    name: base64.b64decode(blob, validate=True)
                    for name, blob in result["files"].items()
                }
                for name, h in record["sha256"].items():
                    assert sha256(assets[name]).hexdigest() == h
                    if name.endswith(".eqg"):
                        packet(assets[name])
                with_src = tmp / "check.png"
                for j, pic in enumerate(photos(ARTICLE.read_bytes()), 1):
                    if j == vol["selected"]:
                        pic.save(with_src)
                        break
                info = quoted(with_src, record["evidence"], assets)
                within = record["written"]["wide"]
                a = within["answer"]
                grading = score(a["text"], expected, a["valid"], i != 0)
                cases.append(
                    dict(
                        question=question,
                        page=page,
                        reference=expected,
                        selected=vol["selected"],
                        order=vol["order"],
                        method=vol["method"],
                        proof=info,
                        reused=result["observation_reused"],
                        seconds=result["seconds"],
                        readback=record["evidence"]["readback"],
                        written=grading,
                        stop=a["stop"],
                        sha256=record["sha256"],
                    )
                )
                if not i:
                    name = "wide-written.eqg"
                    download(tab, name, assets[name], tmp)
                    tab.wait_for_function(
                        "()=>Array.from(document.querySelectorAll('#results img')).every(i=>i.complete&&i.naturalWidth>0)"
                    )
                    tab.evaluate("window.scrollTo(0,0)")
                    screen(tab, tmp / "book.png")
            tab.locator("#reset").click()
            tab.locator("#idle").wait_for(state="visible")
            tab.locator("#pageType").select_option("none")
            tab.locator("#questionInput").fill(x.ILLUSTRATE)
            tab.locator("#mode").select_option("illustrate")
            outp = submit(tab)
            assert outp["record"]["mode"] == "illustrate"
            n = 0
            for name, blob in outp["files"].items():
                if name.endswith(".eqg"):
                    marks = packet(base64.b64decode(blob, validate=True))
                    if name == "drawings.eqg":
                        n = len(marks)
            atlas = dict(
                reply=outp["record"]["reply"],
                drawings=n,
                sha256=outp["record"]["sha256"],
            )
        finally:
            browser.close()
    assert not issues, issues
    target = out.parent / "book.png"
    with Image.open(tmp / "book.png") as sample:
        sample.verify()
    with target.open("xb") as f:
        f.write((tmp / "book.png").read_bytes())
    return dict(
        cases=cases, illustration=atlas, screen=digest(target), no_external=True
    )


def main(key):
    assert key in ("commands", "browser")
    out = x.DESK / ("workstation-" + key + ".json")
    assert not out.exists()
    assert digest(ARTICLE) == PRINT
    cpu = json.loads((x.DESK / "cpu.json").read_text())
    assert cpu["source"]["notice.png"] == digest(NOTICE)
    bound = c.pins(
        [
            *x.runtime_files(),
            Path(__file__).resolve().relative_to(Path.cwd()),
            ARTICLE,
            NOTICE,
            "docs/document-reader.md",
            x.DESK / "cpu.json",
            x.DESK / "gpu.json",
        ]
    )
    a = perf_counter()
    with TemporaryDirectory() as home:
        tmp = Path(home)
        info = check_commands(tmp) if key == "commands" else check_browser(tmp, out)
    c.verify(bound)
    print(
        key,
        c.save(
            out,
            dict(
                stage="workstation-" + key,
                bindings=bound,
                wall=perf_counter() - a,
                **info,
            ),
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
