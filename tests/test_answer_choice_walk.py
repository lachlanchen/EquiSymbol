"""Exercise the same archive verifier that will read the real browser trials."""

import torch
import pytest
from equisymbol.visual_dialogue import session, prompt, automatic
from test_answer_choice_ui import Stub, scene as page_scene, caller as local_model, s
from research.answer_choice.browser import book_check

scene = page_scene
caller = local_model


def test_archive_grading():
    q = dict(
        entry=dict(
            head="水",
            slots=[
                dict(field="bronze", digest="abc"),
                dict(field="Mandarin", reading="音"),
            ],
        ),
        title=dict(text="水"),
        answer=dict(valid=True),
        output_mode="mixed",
        segments=[dict(text="音"), dict(mark="abc")],
    )
    assert book_check(q, "水", ["=Mandarin", "bronze"])
    assert not book_check(q, "水", ["bronze", "=Mandarin"])
    assert not book_check(q, "木", ["=Mandarin", "bronze"])
    assert not book_check(q, "水", ["=Mandarin", "oracle"])
    q["answer"]["valid"] = False
    assert not book_check(q, "水", ["=Mandarin", "bronze"])


def test_browser_archive(scene, tmp_path, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    from research.answer_choice.browser import desk, submit, picture

    f, reader = scene

    class Selector(Stub):
        def select(self, model, value):
            obj = super().select(model, value)
            obj["image"] = session.show(
                model.proc, model.detector, value, prompt.ASK
            ).hash
            return obj

    head = Selector("compose", "quote", "write")
    joint = automatic.Reader(reader, head, recommended=True)
    proj = session.network.projector

    def halt(net, x):
        values = proj(net, x)
        values[:, prompt.END] = 10000.0
        return values

    monkeypatch.setattr(session.network, "projector", halt)
    with torch.no_grad(), desk.open_tab(
        reader.model, tmp_path, reader, automatic=joint
    ) as tab:
        tab.page.set_default_timeout(14000)
        for mode in ("compose", "quote", "write"):
            tab.visit("none", "zh")
            assert tab.loc("autoMode").is_checked()
            if mode != "write":
                picture(tab, "page", "png", s.png(f.plane))
            tab.loc("question").fill("请读图")
            result, doc = submit(tab, mode, mode)
            assert result["picked"] and result["archive"] and not result["error"]
            if mode != "write":
                assert doc["lookup"] is False
