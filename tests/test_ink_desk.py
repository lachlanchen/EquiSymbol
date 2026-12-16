"""The browser exchange format must preserve grouped, untranscribed images."""

from pathlib import Path
from copy import deepcopy
import json

import orjson
import pytest
from PIL import Image
from radial import stream_ink_desk as desk
from radial.ilm.language import Lens, Reply
from radial.ilm.tokens import vocabulary
from radial.stream_written_page import square
from equisymbol.continuation import Continuation, History
from equisymbol.pipeline import Pipeline


class Fixture:
    parameters = 37

    def __init__(self, pin):
        self.digest = pin

    def write(self, q, p, **options):
        self.last = options
        if p is None:
            p = q
        mark = square(bytes(range(256)))
        field = "source" if p is not q else "question"
        return Reply(
            desk.Folio((mark, p.cells[0], p.cells[1])),
            Lens((None,) * 3),
            "eos",
            (
                dict(action="draw"),
                dict(action="lift", field=field, position=0),
                dict(action="lift", field=field, position=1),
            ),
            trace=dict(
                weights=self.digest,
                renderer="shared",
                feedback="pictures",
                readback="exact" if options["project"] else "none",
                boundaries=dict(format="ink-events/1", events=["stamp", "field", 2]),
                events=[
                    dict(verb=0, width=1),
                    dict(verb=4, width=0),
                    dict(verb=1, width=2),
                    dict(verb=2, width=0),
                ],
            ),
        )


@pytest.fixture
def service(monkeypatch):
    def load(path, digest, *, projection, layer):
        if "fail" in path.name:
            raise ValueError("Changed weights")
        return Continuation(Fixture(digest), layer=layer)

    monkeypatch.setattr(desk, "load", load)
    return desk.Studio(
        [desk.Profile(k, Path(k), v * 64) for k, v in (("one", "1"), ("two", "2"), ("fail", "3"))],
        Pipeline().layer,
    )


def packet(s, index=0, **kwargs):
    a = dict(
        op="inkwriter",
        method="write",
        model=list(s.options)[index],
        question=dict(parts=[dict(text="Which word?")]),
        source=dict(parts=[dict(text="语文")]),
    )
    a.update(kwargs)
    return orjson.loads(orjson.dumps(s.request(a), option=orjson.OPT_SERIALIZE_NUMPY))


def image():
    im = Image.new("RGB", (18, 17), (8, 138, 99))
    im.putpixel((5, 4), (255, 255, 255))
    return desk.library.encode(desk.library.png(im))


def test_edit_and_return(service, tmp_path):
    first = packet(service)
    assert first["answer"]["letters"][-2:] == ["语", "文"]
    chain = desk.stored(first["history"])
    view = service.request(dict(op="inkwriter", method="strip", history=first["history"]))
    assert view["prior"]["fingerprint"] == chain.visual.fingerprint
    assert view["prior"]["events"] == chain.events and view["prior"]["file"] is None
    assert chain.events == ("stamp", "field", 2)
    for name, body in chain.files().items():
        (tmp_path / name).write_bytes(body)
    assert History.load(tmp_path) == chain
    second = packet(
        service,
        1,
        history=first["history"],
        through=2,
        edits=[dict(at=0, put=dict(mark=image()))],
        anonymous=True,
    )
    assert second["prior"]["events"] == [1, "field"]
    assert second["profile"]["name"] == "two"
    assert second["history"]["manifest"]["events"] == [1, "field", "stamp", "field", 2]
    assert (
        desk.stored(second["history"]).visual.cells[0]
        == desk.library.part(dict(mark=image())).anonymous()
    )
    assert desk.stored(first["history"]) == chain
    assert service.pipe.writer.last["prefix"].fingerprint == second["prior"]["fingerprint"]
    assert not set(second["answer"]) & {"tokens", "letters", "interpretation"}
    assert all("letters" not in second[k] for k in ("source", "question"))
    trimmed = packet(service, history=first["history"], through=0)
    assert trimmed["history"] == first["history"]


def test_channel_equivalence(service):
    a = packet(service)
    b = packet(service, question=dict(parts=[dict(tokens=vocabulary().encode("Which word?"))]))
    assert a["question"]["working"] == b["question"]["working"]
    assert a["history"] == b["history"]
    c = packet(
        service, question=dict(parts=[dict(mark=image()), dict(ink=a["question"]["working"]["file"])])
    )
    assert c["question"]["working"]["count"] == a["question"]["working"]["count"] + 1


def test_invalid_prefix(service):
    h = packet(service)["history"]
    for extra in (
        dict(through=4),
        dict(through=True),
        dict(through=1, edits=[dict(at=1, put=dict(text="x"))]),
        dict(edits=[dict(at=1, put=dict(text="xy"))]),
        dict(edits=[dict(at=0, put=dict(text="x"))] * 2),
    ):
        with pytest.raises(ValueError):
            packet(service, history=h, **extra)
    for changes in (
        {"cells": 4},
        {"events": ["stamp", 2]},
        {"sha256": "1" * 64},
        {"other": 0},
        {"checksum": "d" * 64},
    ):
        item = deepcopy(h)
        item["manifest"].update(changes)
        with pytest.raises(ValueError):
            packet(service, history=item)
    with pytest.raises(ValueError):
        desk.stored(dict(manifest=h["manifest"], ink=None))


def test_writer_identity(service, tmp_path):
    got = service.request(dict(op="inkwriter", method="catalogue"))
    assert [v["name"] for v in got["profiles"]] == ["one", "two", "fail"]
    assert all("path" not in v for v in got["profiles"])
    initial = packet(service)
    for kw in (
        dict(model="stale"),
        dict(path="/tmp"),
        dict(anonymous=1),
        dict(limit=True),
        dict(limit=193),
        dict(through=0),
    ):
        with pytest.raises(ValueError):
            packet(service, **kw)
    with pytest.raises(ValueError, match="Changed weights"):
        packet(service, 2)
    assert service.loaded is None and service.pipe is None
    assert packet(service)["profile"] == initial["profile"]
    cfg = tmp_path / "test.json"
    (tmp_path / "weights").write_bytes(b"example")
    cfg.write_text(json.dumps(["Address", dict(name="test", path="weights", weights="0" * 64)]))
    profiles = desk.catalogue(cfg)
    assert profiles[1].path == tmp_path / "weights"
    with pytest.raises(ValueError):
        desk.Studio(profiles + profiles, service.layer)
    with pytest.raises(ValueError):
        desk.Profile("missing", Path("."), "0" * 64, overlay=Path("abc"))
