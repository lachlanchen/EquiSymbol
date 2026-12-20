"""Interaction check. Dummy weights only. No fixture answers in public examples."""

from pathlib import Path
from threading import Thread
from zipfile import ZipFile
import json
import os

import pytest

from equisymbol.visual_dialogue import web
from test_visual_dialogue_web import writer as writer

pytest_plugins = ["test_visual_dialogue_session"]


def controls(page, base, d):
    caught = []
    page.on("pageerror", lambda e: caught.append(str(e)))
    page.on(
        "console", lambda msg: caught.append(msg.text) if msg.type == "error" else None
    )
    page.set_default_timeout(14000)
    page.goto(base + "/?sample=train&lang=zh")

    def wait():
        page.wait_for_function(
            "()=>!document.querySelector('#ask').disabled || !document.querySelector('#error').hidden"
        )
        assert page.locator("#error").is_hidden(), page.locator("#error").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

    def tap(id):
        page.locator("#" + id).click()
        wait()

    def export(id):
        with page.expect_download() as res:
            tap(id)
        return Path(res.value.path())

    wait()
    assert page.locator("#picture").is_visible()
    assert page.locator("#questionPicture").is_visible()
    if d:
        page.screenshot(path=d + "/ready.png", full_page=True)
    tap("ask")
    assert page.locator("#reading").is_visible()
    assert page.locator("#follow").is_checked()
    assert page.locator("#strokes img").count() == 1
    if d:
        page.screenshot(path=d + "/layout.png", full_page=True)
    tap("otherQ")
    tap("ask")
    with ZipFile(export("saveAll")) as z:
        assert json.loads(z.read("reply.json"))["turn"] == 2
        assert z.read("answer.eqg") == export("saveAnswer").read_bytes()
        assert z.read("answer.png") == export("savePng").read_bytes()
    tap("flip")
    assert page.locator("#output").is_hidden()
    tap("inspect")
    tap("remove")
    tap("restore")
    tap("region")
    box = page.locator("#picture").bounding_box()
    assert box and box["height"] >= 32
    x, y = box["x"] + 5, box["y"] + 5
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 30, y + 29, steps=3)
    page.mouse.up()
    assert export("getClip").stat().st_size > 0
    tap("reset")
    page.set_viewport_size({"width": 390, "height": 810})
    page.goto(base + "/?sample=parcel&lang=en")
    wait()
    tap("ask")
    if d:
        page.screenshot(path=d + "/phone.png", full_page=True)
    tap("reuse")
    assert page.locator("#pageInfo").is_visible()
    assert page.locator("#question").is_visible()
    tap("typePage")
    page.fill("#source", "A sentence.")
    tap("print")
    page.fill("#question", "What?")
    tap("ask")
    tap("forget")
    assert page.locator("#output").is_hidden()
    assert not caught, caught


def test_two_page_interaction(request):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    model = request.getfixturevalue("writer")
    model.about = dict(
        model="fixture", source="Local/test-weights", device="cpu", parameters=1
    )
    with web.Studio(0, model) as server:
        owner = Thread(target=server.serve_forever)
        owner.start()
        try:
            with sync_playwright() as pw:
                if not Path(pw.chromium.executable_path).exists():
                    pytest.skip("Local Chromium required")
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    page = browser.new_page(viewport=dict(width=1360, height=940))
                    controls(
                        page,
                        f"http://127.0.0.1:{server.server_port}",
                        os.getenv("LOCAL_TEST_VIEW"),
                    )
                finally:
                    browser.close()
        finally:
            server.shutdown()
            owner.join()
