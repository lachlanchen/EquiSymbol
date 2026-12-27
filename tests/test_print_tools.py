from collections import OrderedDict
from itertools import product
from types import SimpleNamespace as Bag
from threading import Lock
from time import monotonic
import subprocess
import shutil

import pytest
from equisymbol import glyph_table, serve, workbench, writing_table
from equisymbol.visual_dialogue import reading


def test_controls():
    for book, course, experimental, quote in product((False, True), repeat=4):
        src = serve.table.script(book)
        if experimental:
            src = writing_table.controls(src)
        src = serve.read_together.script(glyph_table.script(src))
        if course:
            src = serve.lesson_room.interface(src)
        ui = workbench.controls(src, named=quote)
        assert ui.count(b"function toolRequest(") == 1
        assert ui.count(b"function matchProblem(") == 1
        assert ui.count(b"await call(toolRequest(whole, body)") == 1
        assert b"async function submit(whole = false)" in ui
        if shutil.which("node"):
            subprocess.run(["node", "--check", "-"], input=ui, check=True)


def test_room_limits_and_data():
    q = reading.take("你好")
    tab = Bag(token="abcd", epoch=3, slot=dict(page=q, question=q))
    reset = []
    tab.reset = lambda: reset.append(True)
    tab.state = lambda: dict(tab=tab.token)
    page = dict(op="detail", tab=tab.token, version=tab.epoch, limit=33)
    req = dict(op="named", tab=tab.token, version=tab.epoch)
    for item in [
        dict(page, limit=None),
        dict(page, version=2),
        dict(page, limit=False),
        req,
        dict(req, input={"kind": "arbitrary"}),
    ]:
        with pytest.raises(ValueError):
            workbench.request(tab, item)
    assert workbench.request(tab, page) == q
    assert not reset
    archive = Bag(
        dispatch=lambda *a: "ordinary",
        lock=Lock(),
        tabs=OrderedDict(a=(monotonic(), tab)),
    )
    dispatcher = workbench.ReadTools(archive, None)
    assert dispatcher.dispatch("a", {"op": "write"}, None) == "ordinary"
    with pytest.raises(ValueError):
        dispatcher.dispatch("other", page, None)
    tab.slot["page"] = None
    assert workbench.request(tab, req) == q
    with pytest.raises(ValueError):
        dispatcher.dispatch("a", req, None)
    assert not reset


def test_no_entry_replies_are_explicit():
    stub = Bag(
        report=dict(complete=False, status="title_absent"),
        stop="abstain",
        files={},
        eqg=None,
    )
    pack = workbench.report(stub, True, monotonic())
    assert pack["status"] == "title_absent" and "stream" not in pack
    assert not pack["complete"] and pack["size"] == 0
