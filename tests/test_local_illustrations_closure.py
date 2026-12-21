import orjson
from types import SimpleNamespace
import pytest
from research.local_illustrations import emit, audit
from equisymbol.visual_dialogue import (
    illustrated_reading as r,
    visible_subject as v,
    ink,
)
from radial.stream_folio import png
from test_local_illustrations_runtime import point

pytest_plugins = ["test_local_illustrations_runtime"]


def test_photographic_replay(engines):
    book, caption, direction = engines
    cam = r.OpticalInput()
    ptr = SimpleNamespace(network=None, read=lambda pic: point("水"))
    observer = r.Reader(
        cam, ptr, caption, book, "commons", "local", direction=direction
    )
    pic = ink.snapshot("水")
    raw = png(pic)
    source = {"rgb": ink.visual_hash(pic), "png": emit.c.digest(raw)}
    assert emit.process_duration() > 0
    rec = emit.run({"local": observer}, raw, source, 0, emit.c.digest)
    form = orjson.loads(orjson.dumps(rec))["arms"]["local"]
    assert form["decision"]["name"] == "水"
    old = dict(
        arms={"point": form["decision"]},
        pages=[
            dict(packet=form["packet"], name="水", status="opened", reply=form["reply"])
        ],
        direction={},
        points={"joint": form["point"]},
    )

    def verify():
        return audit.verify_output(
            form, old, "local", emit.c.digest, book, caption, pic, direction
        )

    assert verify() == (True, True)
    form["reply"]["marks"] = []
    with pytest.raises(AssertionError):
        verify()
    form["reply"] = None
    with pytest.raises(AssertionError):
        verify()
    cam.camera.eye.model.eval()
    assert cam.camera.eye.model.prior.size == 27**4
    assert v.lexicon()
    with pytest.raises(ValueError):
        emit.run({"local": observer}, raw + b" ", source, 1, emit.c.digest)
