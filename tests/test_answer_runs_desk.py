"""A photographed source cut and the written answer have different jobs."""

import subprocess
from types import SimpleNamespace as Record
import pytest
import torch
from PIL import Image
from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.compose import compose
from equisymbol.answer_runs import cli, desk, server


def test_tasks_on_shared_storage():
    class Body:
        def __init__(self):
            self.values = torch.full((8,), 1.0)
            self.active = False

        def delta_state(self):
            return {"r": self.values}

        def load_delta(self, d):
            self.values.copy_(d["r"])
            if self.values[0] == 4:
                raise ValueError("partial")

        def enable(self, b):
            self.active = b

    body = Body()
    layers = desk.Tasks(body, {"r": torch.full((8,), 3.0)})
    for task, y in (("reader", 3.0), ("reader", 3.0), ("translation", 1.0)):
        layers.select(task)
        assert body.active and torch.all(body.values == y)
    layers.deltas["reader"]["r"].fill_(4.0)
    with pytest.raises(ValueError):
        layers.select("reader")
    assert layers.current is None
    layers.select("translation")
    assert torch.all(body.values == 1.0)


def test_location_must_preserve_picture_even_on_repeated_spelling():
    a = Glyph.from_image(Image.new("RGBA", (6, 9), "red"))
    b = Glyph.from_image(Image.new("RGBA", (6, 9), "green"))
    known = compose("木").page.ink.cells[0]
    sheets = PairedStrip(Folio((a, b)), Folio((known, known)))
    original = Record(eqr=sheets.eqr)
    answer = PairedStrip(Folio((known,)), Folio((known,)))
    case = dict(
        quote=sheets.select(0, 1).eqr,
        packet=answer.eqr,
        interval=[0, 1],
        matches=2,
        text="木",
        status="answer",
    )
    eye = Record(read=lambda packet: Record(text="木", eqr=packet))
    ink = Record(observed=lambda packet: PairedStrip.loads(packet).reading.cells)
    res, cut = desk.recover(eye, ink, original, case)
    assert res.eqr != cut.eqr
    assert cut.eqr == case["quote"]
    for variant in [
        dict(quote=res.eqr),
        dict(interval=[1, 2]),
        dict(packet=None),
        dict(matches=0),
        dict(text="本"),
        dict(quote=None),
    ]:
        with pytest.raises(ValueError):
            desk.recover(eye, ink, original, {**case, **variant})
    empty = dict(packet=None, quote=None, matches=0, interval=None, status="declined")
    assert desk.recover(eye, ink, original, empty) == (None, None)
    with pytest.raises(ValueError):
        desk.recover(eye, ink, original, {**empty, "status": "limit"})


def test_loopback_extension():
    s = server.script()
    assert s.count(b"X-Quote-Reader") == 1 and b"X-Ink-Run" in s
    assert b"changeMode('answer')" in s
    subprocess.run(["node", "--check"], input=s, check=True)
    k = server.REQUEST.set({"reader": "small"})
    try:
        srv = server.Bridge(Record(writer=None, submit=lambda *a, **kw: kw))
        assert srv.submit("p", "answer", "q") == {"reader": "small"}
    finally:
        server.REQUEST.reset(k)
    with pytest.raises(LookupError):
        srv.submit("p", "answer", "q")


def test_compatible_cli(tmp_path):
    for mode in ("small", "page"):
        p, q, args = cli.parse(
            ["--file", "input.eqr", "--question", "what?", "--reader", mode]
        )
        assert p.name == "input.eqr" and q == "what?"
        assert args.mode == "answer" and args.reader == mode
    for params in (
        ["--text", "p", "--reader", "small"],
        ["--reader", "page"],
        ["--file", "p", "--out", str(tmp_path)],
    ):
        with pytest.raises(SystemExit):
            cli.parse(params)
