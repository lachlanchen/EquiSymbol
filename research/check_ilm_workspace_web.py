"""Exercise the live, loopback-only web workbench against the Python receipts."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.request import urlopen
from base64 import b64decode
from tempfile import mkdtemp

import numpy as np
from playwright.sync_api import sync_playwright
from PIL import Image

from .check_ilm_pipeline import print_it, ASK, PASSAGE, HOME
from .check_ilm_workspace_start import HOME as LOCAL
from .emit_stream_inline import cpu, receipt
from radial.stream_ink_sheet import unpack
from radial.stream_folio import Glyph
from radial.ilm.tokens import vocabulary

BASE = "http://127.0.0.1:8180"
STUDY = HOME / "studio"


def sha(data):
    return sha256(data).hexdigest()


def check(p, pin):
    blob = p.read_bytes()
    assert sha(blob) == pin
    return json.loads(blob)


def status():
    with urlopen(BASE + "/api/model", timeout=10) as req:
        return json.load(req)["fingerprint"]


def main(result, launch):
    c = cpu()
    start = perf_counter()
    direct = check(HOME / "result.json", result)["checks"]
    before = check(LOCAL / "expected.json", launch)
    assert before["existing"] == status()
    loaded = before["loaded"][0]["pages"]
    for uri, expected in loaded.items():
        with urlopen(BASE + uri, timeout=10) as response:
            assert sha(response.read()) == expected
    dst = Path(mkdtemp(dir=LOCAL))
    target = STUDY / "browser.json"
    assert not target.exists() and __debug__
    runs = {}
    log = []
    screens = {}
    public = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width": 1420, "height": 1040}, accept_downloads=True)
            page.set_default_timeout(25000)
            page.on("pageerror", lambda error: log.append(str(error)))
            page.on(
                "request",
                lambda req: log.append("remote")
                if not req.url.startswith((BASE + "/", "data:", "blob:"))
                else None,
            )

            def screenshot(name, share=False):
                page.evaluate("document.fonts.ready.then(()=>true)")
                assert page.evaluate("document.body.scrollWidth<=innerWidth")
                page.evaluate(
                    "() => Promise.all([...document.images].filter(x=>x.src).map(i=>i.decode()))"
                )
                path = dst / (name + ".png")
                page.screenshot(path=path, full_page=True, animations="disabled")
                with Image.open(path) as im:
                    assert im.height >= 600
                    screens[name] = dict(size=im.size, sha=sha(path.read_bytes()))
                if share:
                    public[name] = path.read_bytes()

            def run(name, control="#run", compare=None, fail=False):
                with page.expect_response(BASE + "/api/glyph", timeout=85000) as promise:
                    page.locator(control).first.click()
                res = promise.value
                body = res.body()
                decoded = json.loads(body)
                if fail:
                    assert decoded["event"] == "error"
                    page.locator("#error").wait_for(state="visible")
                    return
                assert decoded["event"] == "workbench", decoded.get("error")
                page.locator("#results:not([hidden])").wait_for()
                page.wait_for_function("!document.querySelector('#lang').disabled")
                assert not page.locator("#error").is_visible()
                assert page.evaluate("document.body.scrollWidth<=innerWidth")
                for q in ("question", "source"):
                    if decoded.get(q):
                        for k in ("original", "working"):
                            v = decoded[q][k]
                            if v:
                                ink = unpack(b64decode(v["file"]))
                                assert ink.fingerprint == v["fingerprint"] and len(ink) == v["count"]
                (dst / (name + ".json")).write_bytes(body)
                a = decoded.get("answer")
                pred = decoded.get("prediction")
                summary = dict(
                    method=decoded["method"],
                    response=sha(body),
                    seconds=decoded["seconds"],
                    status=decoded.get("status"),
                    question=decoded["question"]["working"]["fingerprint"],
                )
                if a is not None:
                    orig = decoded.get("before", a)
                    ink = unpack(b64decode(a["file"]))
                    observed = unpack(b64decode(orig["file"]))
                    assert (
                        ink.fingerprint == a["fingerprint"]
                        and observed.fingerprint == orig["fingerprint"]
                    )
                    for x, y, s in zip(ink.cells, observed.cells, a["origins"], strict=True):
                        assert x.digest == s["emitted"] and y.digest == s["observed"]
                        if s["action"] == "draw":
                            assert s["where"] is None
                        elif s["field"] != "separator":
                            assert s["where"]["position"] == s["position"]
                    summary.update(
                        ink=ink.fingerprint,
                        evidence=observed.fingerprint,
                        stop=a["stop"],
                        length=len(ink),
                    )
                    if compare:
                        r = (
                            direct[compare]
                            if not compare.startswith("book")
                            else direct["full"]["paths"]["typed"]
                        )
                        for k in ("ink", "evidence", "stop", "length"):
                            assert summary[k] == r[k], (k, name)
                        if compare.startswith("book"):
                            assert (
                                decoded["selection"]["subject"]["fingerprint"]
                                == direct["full"]["selected"]
                            )
                            assert decoded["document"]["digest"] == direct["full"]["page"]
                        if compare == "translate":
                            assert a["interpretation"] == direct["reading"]
                if pred:
                    summary["vectors"] = {
                        key: sha(np.asarray(pred[key], dtype=np.float32).tobytes())
                        for key in ("prediction", "erased", "diagnostic")
                    }
                    assert pred["indices"] == [0]
                    baseline = direct["masked"]["digests"]
                    assert all(summary["vectors"][k] == baseline[k] for k in ("prediction", "erased"))
                    assert (
                        summary["vectors"]["diagnostic"]
                        == baseline["replaced" if name == "reveal-edit" else "original"]
                    )
                runs[name] = summary
                return decoded

            page.goto(BASE + "/library?lang=en&sample=reading")
            assert (
                page.locator("#results").is_hidden() and page.locator("#method").input_value() == "read"
            )
            text = run("text", compare="text")
            screenshot("passage", True)
            with page.expect_download() as saved:
                page.locator("#top .links button").first.click()
            stream = saved.value.path().read_bytes()
            assert stream == b64decode(text["answer"]["file"])
            page.locator("#top .links button").nth(1).click()
            back = run("reentry")
            assert back["question"]["working"]["fingerprint"] == text["answer"]["fingerprint"]

            def example(name):
                page.select_option("#sample", name)
                assert page.locator("#results").is_hidden()

            example("reading")
            page.select_option("#question select", "tokens")
            page.fill("#question textarea", json.dumps(vocabulary().encode(ASK)))
            run("tokens", compare="text")
            for id_, s in (("question", ASK), ("source", PASSAGE)):
                path = dst / (id_ + ".png")
                print_it(s).save(path)
                page.select_option(f"#{id_} select", "image")
                page.set_input_files(f"#{id_} input[type=file]", str(path))
            views = run("crops", compare="printed")
            for k in ("question", "source"):
                camera = views[k]["pages"][0]
                view = views[k]["original"] or views[k]["working"]
                assert view["fingerprint"] == direct["images"]["passage" if k == "source" else k]["raw"]
                assert len(camera["boxes"]) == view["count"]
            assert page.locator(".camera canvas").count() == 2
            page.locator(".camera canvas").last.click()
            screenshot("print", True)
            example("cover")
            page.fill("#sites", "1")
            run("reveal")
            last = "#streams > section:last-child"
            page.locator(last + " .edit input:not([hidden])").fill("L")
            setup = run("changed", control=last + " .edit button")
            assert setup["source"]["changed"] == [0]
            run("reveal-edit")
            screenshot("mask", True)
            page.select_option("#method", "read")
            run("edited-span", compare="edited")
            example("ink")
            run("translation", compare="translate")
            page.click("#lang")
            assert page.locator("html").get_attribute("lang") == "zh-Hans"
            screenshot("translation", True)
            example("mountain")
            run("book", compare="book")
            screenshot("entry")
            example("river")
            missing = run("absent")
            assert missing["status"] == "absent" and "answer" not in missing
            example("empty")
            page.select_option("#question select", "mark")
            mark = Image.new("RGB", (7, 9), (1, 77, 170))
            mark.save(dst / "mark.png")
            page.set_input_files("#question input[type=file]", str(dst / "mark.png"))
            product = run("unnamed")
            visual = unpack(b64decode(product["question"]["working"]["file"]))
            assert visual.cells == (Glyph.from_image(mark),) and product["question"]["letters"] == [None]
            page.select_option("#question select", "tokens")
            page.fill("#question textarea", "99999999")
            run("invalid", fail=True)
            page.set_viewport_size({"width": 385, "height": 844})
            example("reading")
            page.check("#anonymous")
            mobile = run("mobile", compare="text")
            assert "letters" not in mobile["answer"] and "letters" not in mobile["question"]
            screenshot("phone", True)
            assert not log, log
        finally:
            browser.close()
    assert status() == before["existing"]
    # These public examples contain only our typed inputs and free local model outputs.
    for name, blob in public.items():
        (STUDY / (name + ".png")).write_bytes(blob)
    metadata = dict(
        replay=result,
        startup=launch,
        legacy_status=status(),
        pages=loaded,
        screens=screens,
        published=sorted(public),
        runs=runs,
        page_reader=views["page_reader"],
        code=sha(Path(__file__).read_bytes()),
        service=before["code"],
        errors=log,
        invalid_rejected=True,
        client_only=receipt(c, start),
    )
    target.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(sha(target.read_bytes()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
