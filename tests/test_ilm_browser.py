"""Isolated loopback UI smoke. Full generation is measured separately."""

from types import SimpleNamespace as NS
from threading import Thread
import pytest
from equisymbol import ilm_room

pytest_plugins = ["test_shared_reader"]


def test_landing(loaded, tmp_path):
    from os import getenv

    driver = pytest.importorskip("playwright.sync_api")
    app = NS(
        _desk=NS(reader=loaded),
        policy=None,
        about={"parameters": 123, "camera": False, "shelf": False},
    )
    with ilm_room.Room(app, 0) as owner:
        t = Thread(target=owner.serve_forever)
        t.start()
        try:
            with driver.sync_playwright() as pp:
                browser = pp.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    for w, h in ((1380, 926), (390, 844)):
                        page = browser.new_page(
                            viewport={"width": w, "height": h}, locale="en-US"
                        )
                        errors = []
                        page.on("pageerror", lambda e: errors.append(str(e)))
                        page.goto(f"http://127.0.0.1:{owner.server_port}/")
                        page.wait_for_selector("#device.ready", state="attached", timeout=10000)
                        assert page.locator("#query").input_value() == ""
                        assert not page.locator("#send").is_disabled()
                        assert page.locator(".output").count() == 0
                        if getenv("INTERNAL_LANDING_CHECK"):
                            page.screenshot(
                                path=getenv("INTERNAL_LANDING_CHECK")
                                + f"/layout-{w}.png",
                                full_page=True,
                            )
                        page.locator("#water").click()
                        assert "水" in page.locator("#query").input_value()
                        assert page.locator(".output").count() == 0
                        page.locator("#language").click()
                        page.locator("#options").click()
                        assert page.locator("#settings").is_visible()
                        assert page.locator("html").get_attribute("lang") == "zh-Hans"
                        assert page.evaluate(
                            "document.documentElement.scrollWidth<=window.innerWidth"
                        )
                        page.locator("#reset").click()
                        page.locator("#send:enabled").wait_for(timeout=10000)
                        assert not page.locator("#query").input_value()
                        assert not errors
                        page.close()
                finally:
                    browser.close()
        finally:
            owner.shutdown()
            t.join(timeout=10)
            assert not t.is_alive()
