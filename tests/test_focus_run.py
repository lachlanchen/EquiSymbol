"""Run the same multi-page checker on generated position scores."""

from runpy import run_path
from equisymbol.day import workbook as w
from equisymbol.glyphs import _input
from equisymbol import visual_memory as vm
from research.visual_memory import requests as r


def test_cpu_ledger(monkeypatch):
    setup = run_path("tests/test_visual_memory.py")
    strip = setup["strip"]
    page = strip(181)
    from base64 import b64decode

    image = b64decode(_input(page)["data"])

    class Reader(setup["TestReader"]):
        def open(self, v):
            return super().open(page if isinstance(v, bytes) else v)

    desk = w.Desk()
    desk.key, desk.engine = "english", Reader()
    monkeypatch.setitem(
        w.READERS,
        "english",
        dict(pin=r.RELEASE, previous=True, compact=False, bookmark=True),
    )
    checked = []
    rows = list(r.page_trials(desk, 0, image, [strip(1)] * 3, checked))
    assert len(checked) == 6
    assert vm.digest(image) == rows[0]["page_sha"]
    assert rows[1]["replay"]["same"] and not rows[2]["replay"]["same"]
    out = r.summary([{**row, "index": i} for i in range(24) for row in rows])
    assert out["exact"] == out["compact"] == out["pixels"] == 72
    assert out["replay_changed"] == 24
    assert out["routes"] == {"certified": 48, "first": 24}
