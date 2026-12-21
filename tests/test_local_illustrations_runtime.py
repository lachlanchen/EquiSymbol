import json
from types import SimpleNamespace
from threading import RLock

import pytest
import torch
from equisymbol.visual_dialogue import (
    illustrated_reading as r,
    visible_subject as v,
    reading,
    ink,
)
from radial.stream_folio import Glyph, png


@pytest.fixture(scope="module")
def engines():
    torch.set_num_threads(1)
    with r.atlas_book.open_book() as book:
        state = r.metadata(r.FILES / "local-illustrations/networks.json", r.NETWORKS)[
            "networks"
        ]

        def restore(name, factory):
            return r.order_paths.load_model(
                factory,
                r.order_paths.ROOT / (name + ".safetensors"),
                state[name]["sha256"],
            )

        yield (
            book,
            restore("caption", r.visual_order.Caption),
            restore("direction", r.order_paths.Direction),
        )


def point(name):
    if not name:
        return v.subject.Point(None, None, None, None)
    tile = Glyph.from_image(ink.snapshot(name))
    return v.subject.Point(
        v.fovea.Where(32.0, 38.0, 1.0, 1.0),
        (0, 0, 64, 76),
        tile,
        v.shape_names.Reading(name, 1.0, 0.5, False, 32, 38, 3),
    )


def systems(engines, name, book=None):
    atlas, caption, direction = engines
    if book is None:
        book = atlas
    calls = []
    reader = SimpleNamespace(
        net=object(),
        about={"components": {"body": 1}},
        lock=RLock(),
        compose=reading.take,
    )
    pointer = SimpleNamespace(network=None, read=lambda im: point(name))

    def finish(image, points, *_args):
        calls.append(1)
        p = points["joint"]
        q = (
            v.from_point(p)
            if name
            else v.Proposal("水", "open", "verified_fallback", True, 0.9)
        )
        return r.vote(q, p, {"reverse": True}, {})

    obj = SimpleNamespace(
        reader=reader,
        points={"joint": pointer},
        _finish=finish,
        inspect=lambda im: finish(im, {"joint": pointer.read(im)}),
    )
    return [
        r.Reader(reader, pointer, caption, book, "test", policy, eye=obj)
        for policy in ("joint", "deferred")
    ], calls


@pytest.mark.parametrize(
    "name,present,expected",
    [("水", True, 2), ("水", False, 1), (None, True, 2), (None, False, 2)],
)
def test_exact_actions(engines, name, present, expected):
    book = None if present else SimpleNamespace(lookup=lambda name: None)
    pair, calls = systems(engines, name, book)
    a, b = (reader.ask("水") for reader in pair)
    assert len(calls) == expected
    assert a.view.title == b.view.title and a.view.title.name == "水"
    assert a.status == b.status == ("opened" if present else "missing")
    assert b.about["called_general"] == (expected == 2)
    if expected == 1:
        assert b.view.order == r.unavailable()
    for x in (a, b):
        info, files = x.export()
        json.dumps(info, allow_nan=False)
        assert ("fixation.eqg" in files) == bool(name)
        assert (x.glyphs is not None) == present
    if present:
        assert a.glyphs.payload == b.glyphs.payload
        assert a.reply.trace() == b.reply.trace()
        assert all(f.unidentified for f in [b.glyphs])


def test_only_optics(engines):
    book, caption, direction = engines
    reader = r.OpticalInput()
    assert reader.net is None
    pointer = SimpleNamespace(network=None, read=lambda pic: point("水"))
    with pytest.raises(ValueError):
        r.Reader(reader, pointer, caption, book, "commons", "joint")
    ask = r.Reader(
        reader, pointer, caption, book, "commons", "local", direction=direction
    )
    for item in ("水", png(ink.snapshot("水")), v.title_stream("水")):
        response = ask.ask(item)
        assert response.status == "opened"
        assert not response.about["called_general"]
        assert len(response.glyphs.ink) > 0
    with pytest.raises(ValueError):
        ask.ask("水", png(ink.snapshot("水")))
    pointer.read = lambda im: point(None)
    empty = ask.ask("水")
    assert (
        empty.status == "unreadable"
        and empty.glyphs is None
        and not empty.about["called_general"]
    )
