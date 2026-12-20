"""Instrumented routes for the browser and direct API, without a fitted checkpoint."""

from types import SimpleNamespace
from io import BytesIO
from zipfile import ZipFile
import json

import numpy as np
import pytest

from equisymbol.visual_dialogue import automatic, workspace
from test_scan_alphabet_browser import scene as original_scene, caller as local_model, s

caller = local_model
scene = original_scene


class Stub:
    def __init__(self, *sequence):
        self.queue = iter(sequence)
        self.head = np.zeros((2, 2))
        self.checksum = "stub"
        self.seen = []

    def select(self, model, x):
        self.seen.append(x)
        name = next(self.queue)
        return dict(
            action=name,
            scores={a: float(a == name) for a in ("write", "quote", "compose")},
            image="test",
            head=self.checksum,
        )


def test_no_book_or_canned_answer_for_missed_page(scene, monkeypatch):
    f, reader = scene
    chooser = automatic.Reader(reader, Stub("quote", "compose", "write"))
    seen = []

    def consult(q, *, mixed):
        seen.append((q, mixed))
        return SimpleNamespace(reply=None)

    monkeypatch.setattr(reader, "consult", consult)
    r = chooser.ask("unfamiliar")
    assert (
        r.packet is None
        and r.decision["operation"] == "book"
        and seen == [("unfamiliar", False)]
    )
    image = f.plane.copy()
    image.putpixel((1, 1), (0, 0, 0))
    r = chooser.ask("other", page=s.png(image))
    assert r.packet is None and r.output.leaf.status == "no_plate"
    assert r.decision["operation"] == "scan" and len(seen) == 1
    assert chooser.choose("generic", image)["operation"] == "ask"


def test_explicit_works_without_selector(scene):
    f, reader = scene
    obj = workspace.Workspace(reader.model, library=reader)
    try:
        with pytest.raises(ValueError, match="automatic"):
            obj.process(
                dict(
                    op="auto", question={"kind": "text", "value": "hello"}, revision=0
                ),
                lambda m: None,
            )
    finally:
        obj.close()


def test_automatic_upload_and_manual_override(scene, tmp_path):
    pytest.importorskip("playwright.sync_api")
    from research.visual_dialogue.desk import open_tab

    f, reader = scene
    head = Stub("compose")
    joint = automatic.Reader(reader, head, recommended=False)
    with open_tab(reader.model, tmp_path, reader, automatic=joint) as tab:
        tab.page.set_default_timeout(12000)
        tab.visit("", "zh", phone=True)
        assert not tab.loc("autoMode").is_checked()
        tab.loc("autoMode").check()
        assert (
            tab.loc("directLabel").is_hidden()
            and tab.loc("askText").inner_text() == "提问"
        )
        tab.loc("pageFile").set_input_files(
            dict(name="page.png", mimeType="image/png", buffer=s.png(f.plane))
        )
        tab.loc("scan").wait_for()
        tab.ready()
        tab.loc("question").fill("给我图和它的题签")
        assert not tab.loc("inlineMode").is_checked()
        tab.events.clear()
        tab.tap("ask")
        events = [r for r in tab.events if not r.get("closed")]
        assert events[0]["event"] == "decision" and events[0]["action"] == "compose"
        assert (
            events[-1]["decision"]["operation"] == "scan"
            and events[-1]["consultation"]["mixed"]
        )
        assert len(head.seen) == 1 and tab.loc("choiceTitle").is_visible()
        assert (
            tab.page.locator("#rows figure").count() == 2
            and tab.page.locator("#rows .typedRun").count() == 1
        )
        tab.loc("entryLog").locator("summary").click()
        with ZipFile(BytesIO(tab.fetch("getEntry"))) as z:
            record = json.loads(z.read("reply.json"))
            assert record["lookup"] is False
            assert z.read("quoted/1.png") == s.png(f.items[1].original.original())
        tab.loc("autoMode").uncheck()
        assert tab.loc("directLabel").is_visible()
