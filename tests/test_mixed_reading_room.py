"""Interface checks through the real reader with small random weights."""

import pytest
from threading import Thread
from playwright.sync_api import sync_playwright
from equisymbol import reading as api, stream_room as room, reading_room as source
from equisymbol.visual_dialogue import layout, reading, mixed

pytest_plugins = ["test_visual_dialogue_session"]


@pytest.fixture
def reader(caller):
    caller.about = dict(source="Fixture", device="cpu", model="random")
    caller.detector = layout.detector()
    return api.Reader(caller)


def notes():
    return [
        (source.UI.parent / "sight_ui/examples" / f"train-page-{j}.png").read_bytes()
        for j in range(2)
    ]


def test_ingredients(reader):
    a, b = notes()
    packet = source.packet(reader.compose("A", a))
    sequence = room.compose(
        [
            packet,
            dict(kind="image", value=source.encoded(b)),
            dict(kind="text", value=" ?"),
        ]
    )
    assert reader.compose("A", a, b, " ?") == sequence
    assert reader.compose("A", b, a, " ?") != sequence
    assert reading.restore(sequence.assets()) == sequence
    assert "A" == mixed.runs(sequence)[0]
    with pytest.raises(ValueError):
        room.compose([dict(kind="positioned", value="bad")])
    with pytest.raises(ValueError):
        room.compose([])
    with pytest.raises(ValueError):
        room.compose([dict(kind="text", value="name", extra=True)])


def test_stream_and_typed(reader):
    im, _ = notes()
    photo, proof = reader.read_stream("A ", im, " B", limit=2)
    assert len(proof["pictures"]) == 1 and proof["route"] == "inline"
    assert reader.compose("A ", im, " B") == photo.question
    reopened = reader.ask(reading.restore(photo.question.assets()), limit=2)
    assert reopened.result.answer.record() == photo.result.answer.record()
    assert reopened.glyphs == photo.glyphs
    for view, opts in [("lexical", {}), ("compact", {"sight": True})]:
        old = reading.ask(reader.model, "A train.", limit=2, **opts)
        new, meta = reader.read_stream("A train.", limit=2, **opts)
        assert new.glyphs == reader.ask("A train.", limit=2, **opts).glyphs
        assert meta["route"] == view
        assert (
            old.result.answer.record() == new.result.answer.record()
            and old.glyphs.payload == new.glyphs.payload
        )


def test_answer_preserves_strip(reader):
    incoming = reader.compose("Read ", notes()[0], " twice.")
    chat = room.Chat(reader.model)
    calls = []
    ans = chat.process(
        dict(
            op="ask",
            question=source.packet(incoming),
            limit=2,
            tab=chat.token,
            revision=0,
        ),
        calls.append,
    )
    assert ans["answer"]["view"]["route"] == "inline"
    assert [evt["index"] for evt in calls[1:]] == list(range(ans["answer"]["count"]))
    assert chat.last.question == incoming
    assert (
        chat.last.glyphs.payload
        == source.reading.Carrier.make(
            source.reading.lexicon(), chat.last.glyphs.ink
        ).payload
    )
    chat.close()


def test_native_cli(reader, tmp_path, capsys):
    import json

    path = tmp_path / "page.png"
    path.write_bytes(notes()[0])
    out = tmp_path / "out"
    expected = reader.compose("Before", notes()[0], " after")
    api.write_answer(
        reader,
        ["Before", api.file_input("--image", str(path)), " after"],
        page=None,
        out=out,
        limit=2,
        sight=False,
    )
    assert reading.folder(out / "question") == expected
    info = json.loads(capsys.readouterr().out)
    assert info["reading"]["route"] == "inline"
    assert (
        api.file_input("--glyphs", str(out / "question/glyphs.eqg")) == expected.glyphs
    )
    with pytest.raises(FileExistsError):
        api.write_answer(reader, ["Fail"], page=None, out=out, limit=2, sight=False)


def test_insert(reader, tmp_path):
    with room.Room(0, reader) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as pw:
                web = pw.chromium.launch(headless=True, args=["--disable-gpu"])
                tab = web.new_page(
                    viewport=dict(width=1192, height=860), accept_downloads=True
                )
                errors = []
                tab.on("pageerror", lambda x: errors.append(str(x)))
                url = f"http://127.0.0.1:{server.server_port}/"
                tab.goto(url + "?lang=en")
                tab.locator("#send:enabled").wait_for()
                assert not tab.locator("#books").count()
                tab.click("#twoNotes")
                tab.locator(".miniature").nth(1).wait_for()
                draft = tab.input_value("#question")
                assert draft.index("〔1〕") < draft.index("〔2〕")
                tab.click("#reversePictures")
                reversed_draft = tab.input_value("#question")
                assert reversed_draft == draft.replace("〔1〕", "..").replace(
                    "〔2〕", "〔1〕"
                ).replace("..", "〔2〕")
                tab.click("#reversePictures")
                assert tab.input_value("#question") == draft
                tab.locator(".miniature button").first.click()
                assert "〔1〕" not in tab.input_value("#question")
                tab.fill("#question", "See  please.")
                tab.locator("#question").evaluate("(q)=>q.setSelectionRange(4,4)")
                tab.locator("#inlineFile").set_input_files(
                    source.UI.parent / "sight_ui/examples/train-page-0.png"
                )
                tab.locator(".miniature").first.wait_for()
                assert tab.input_value("#question") == "See 〔3〕 please."
                tab.locator("#limit").evaluate(
                    "s=>s.add(new Option('2','2',true,true))"
                )
                tab.click("#send")
                tab.locator(".actions button").first.wait_for()
                assert "Writing + pictures" in tab.locator("#feed").inner_text()
                with tab.expect_download() as dl:
                    tab.get_by_role("button", name="Save question").click()
                p = tmp_path / "ask.eqg"
                dl.value.save_as(p)
                assert (
                    reading.opaque(p.read_bytes())
                    == reader.compose("See ", notes()[0], " please.").glyphs
                )
                assert not errors
                web.close()
        finally:
            server.shutdown()
            worker.join()
