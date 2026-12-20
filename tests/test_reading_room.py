"""Local interface exercises a real, randomly initialized transformer without forcing its reply."""

from threading import Thread
from io import BytesIO
from base64 import b64decode
from PIL import Image
from playwright.sync_api import sync_playwright
import pytest
from equisymbol import reading_room as ui
from equisymbol.visual_dialogue import layout, reading

pytest_plugins = ["test_visual_dialogue_session"]


@pytest.fixture
def model(caller):
    caller.about = dict(source="Fixture", device="cpu", model="random")
    caller.detector = layout.detector()
    return caller


def test_follow_guard_and_packets(model):
    chat = ui.Chat(model)
    question = {"kind": "text", "value": "How are you?"}
    msg = dict(op="ask", question=question, limit=2, **chat.state)
    msg.pop("page")
    events = []
    reply = chat.process(msg, events.append)
    assert reply["answer"]["count"] in (1, 2)
    assert events[0]["path"] == "readback"
    assert [r["index"] for r in events[1:]] == list(range(reply["answer"]["count"]))
    assert reply["follow"] == reply["answer"]["complete"]
    raw = chat.process(dict(op="save", field="question", **chat.state), events.append)[
        "input"
    ]
    assert ui.unpack(model, raw).spelling() == question["value"]
    with pytest.raises(ValueError):
        chat.process(msg, events.append)
    with pytest.raises(ValueError):
        chat.process(
            dict(
                op="ask",
                question=question,
                tab=chat.token,
                revision=1,
                follow=True,
                page=question,
            ),
            events.append,
        )
    chat.close()


def test_roundtrip_positioned(model):
    file = ui.UI.parent / "sight_ui/examples/train-page-0.png"
    src = reading.take(file.read_bytes(), model.detector)
    raw = ui.packet(src)
    again = ui.unpack(model, raw)
    assert src.picture().tobytes() == again.picture().tobytes()
    assert src.glyphs == again.glyphs
    raw["value"].pop("paper.png")
    with pytest.raises(ValueError):
        ui.unpack(model, raw)


def test_browser_local_io(model, tmp_path):
    with ui.Room(0, model) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as client:
                browser = client.chromium.launch(headless=True, args=["--disable-gpu"])
                page = browser.new_page(
                    viewport={"width": 1100, "height": 825}, accept_downloads=True
                )
                errors = []
                page.on("pageerror", lambda ex: errors.append(str(ex)))
                url = f"http://127.0.0.1:{server.server_port}/"
                page.goto(url + "?lang=en")
                page.locator("#send:enabled").wait_for()
                assert page.locator("#intro").is_visible()
                assert page.locator("#question").is_visible()
                page.locator("#limit").evaluate(
                    "(s)=>{s.add(new Option('2','2'));s.value='2'}"
                )
                page.locator("#translation").click()
                page.locator("#send").click()
                page.locator(".actions, #error:not(:empty)").first.wait_for(
                    timeout=12000
                )
                assert not page.locator("#error").inner_text(), page.locator(
                    "#error"
                ).inner_text()
                assert page.locator(".response .strip").count() == 1
                with page.expect_download() as download:
                    page.get_by_role("button", name="Save question").click()
                path = tmp_path / "input.eqg"
                download.value.save_as(path)
                line = reading.restore({"glyphs.eqg": path.read_bytes()}).spelling()
                assert line.startswith("Translate")
                page.locator("#open").set_input_files(path)
                page.locator("#pageTag").wait_for()
                page.locator("#dropPage").click()
                page.locator("#reset").click()
                page.locator("#compare").click()
                page.locator("#note").wait_for()
                page.locator("#swap").click()
                page.locator("#send").click()
                page.locator(".actions, #error:not(:empty)").first.wait_for(
                    timeout=12000
                )
                assert not page.locator("#error").inner_text(), page.locator(
                    "#error"
                ).inner_text()
                assert page.locator(".turn").count() == 1
                page.locator(".trace summary").first.click()
                assert page.locator(".preview img").count() == 2
                assert page.locator(".preview label").count() == 1
                page.locator(".preview input").check()
                assert page.locator(".preview canvas").is_visible()
                page.get_by_role("button", name="Try the other note").click()
                page.locator("#note").wait_for()
                expected = Image.open(
                    ui.UI.parent / "sight_ui/examples/train-page-0.png"
                )
                got = Image.open(
                    BytesIO(
                        b64decode(
                            page.locator("#note").get_attribute("src").split(",")[-1]
                        )
                    )
                )
                assert got.tobytes() == expected.tobytes()
                page.set_viewport_size({"width": 375, "height": 760})
                page.goto(url + "?lang=zh")
                page.locator("#send:enabled").wait_for()
                assert page.locator("#intro h1").text_content() == "想读点什么？"
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                assert not errors
                browser.close()
        finally:
            server.shutdown()
            worker.join()


def test_replay_operator(tmp_path, model, monkeypatch):
    from research.visual_input import room
    from equisymbol.visual_dialogue import session, prompt

    # Limit a randomly initialized test writer to two free decisions, then stop
    # so this interface test also follows an earlier turn. No target is prescribed.
    old = session.network.projector
    steps = []

    def bounded(trunk, z):
        y = old(trunk, z)
        steps.append(True)
        if len(steps) % 3 == 0:
            y[:, prompt.END] = 99999.0
        else:
            y[:, prompt.PAD :] = -99999.0
        return y

    monkeypatch.setattr(session.network, "projector", bounded)
    run = room.visit(model, tmp_path)
    assert run["stream_equal"] and run["page_equal"]
    assert len(run["cases"]) >= 10
