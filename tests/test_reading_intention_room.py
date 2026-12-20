from base64 import b64decode
from threading import Thread
from pathlib import Path

import pytest
from equisymbol import form_room
from equisymbol.visual_dialogue import reading
from test_reading_intention_forms import example, resolver


def edition(operation="auto"):
    f = resolver(example(), operation)
    f.reader.model.about = dict(source="Synthetic", model="fixture", device="cpu")
    return f


def test_protocol_uses_glyphs_and_forgets_old_attachments():
    with form_room.Room(0, edition()) as r:
        out = []
        state = r.dispatch("tab", {"op": "hello"}, out.append)
        turn = {
            "tab": state["tab"],
            "revision": state["revision"],
            "op": "consult",
            "question": {"kind": "text", "value": "Read"},
        }
        for key, value in [
            ("follow", True),
            ("page", {}),
            ("revision", 100),
            ("tab", "unknown"),
            ("op", "draw"),
        ]:
            with pytest.raises(ValueError):
                r.dispatch("tab", {**turn, key: value}, out.append)
        result = r.dispatch("tab", turn, out.append)
        assert not result["follow"] and result["revision"] == 1
        z = result["drawing"]
        assert [s["row"] for s in z["forms"]] == [2, 1]
        assert (
            reading.opaque(b64decode(z["answer"]["value"]))
            == example().result.packet.ink
        )
        with pytest.raises(ValueError):
            r.dispatch("tab", turn, out.append)


def test_unselected_request_preserves_the_book_writer(monkeypatch):
    f = edition()
    monkeypatch.setattr(f, "interpret", lambda _: None)
    with form_room.Room(0, f) as room:
        state = room.dispatch("tab", dict(op="hello"), None)
        seen = []

        def plain(self, key, msg, send):
            seen.append(msg["question"]["value"])
            return {"route": "ordinary"}

        monkeypatch.setattr(form_room.stream_room.Room, "dispatch", plain)
        r = room.dispatch(
            "tab",
            {
                "tab": state["tab"],
                "revision": state["revision"],
                "op": "consult",
                "question": {"kind": "text", "value": "Read a book"},
            },
            None,
        )
        assert r == dict(route="ordinary") and seen == ["Read a book"]


def test_desktop_and_mobile_drawing_interface():
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("Local Chromium not installed")
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        for op, w, lang in (("explicit", 390, "zh"), ("auto", 1200, "en")):
            with form_room.Room(0, edition(op)) as http:
                t = Thread(target=http.serve_forever, daemon=True)
                t.start()
                tab = browser.new_page(viewport=dict(width=w, height=840))
                errors = []
                tab.on("pageerror", lambda e: errors.append(str(e)))
                try:
                    tab.goto(f"http://127.0.0.1:{http.server_port}/?lang={lang}")
                    tab.wait_for_selector("body.ready")
                    tab.locator("#question").fill("Read a book")
                    if op == "explicit":
                        tab.locator("#forms").check()
                    else:
                        assert tab.locator("#forms").count() == 0
                    tab.locator("#books").click()
                    tab.wait_for_selector(".drawing .actions", timeout=5000)
                    assert tab.locator(".drawing .proof img").count() == 2
                    assert tab.evaluate(
                        "document.documentElement.scrollWidth<=innerWidth"
                    )
                    actions = tab.locator(".drawing .actions button")
                    with tab.expect_download() as stream:
                        actions.nth(0).click()
                    assert (
                        stream.value.path().read_bytes()
                        == example().result.packet.payload
                    )
                    stream.value.delete()
                    actions.nth(1).click()
                    tab.wait_for_selector("#pageTag:not([hidden])")
                    tab.locator("#dropPage").click()
                    actions.nth(2).click()
                    tab.wait_for_selector("#questionTag:not([hidden])")
                    assert not errors
                finally:
                    tab.close()
                    http.shutdown()
                    t.join()
        browser.close()
