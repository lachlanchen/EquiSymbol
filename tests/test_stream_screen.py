"""Check order, addresses and transport on synthetic writing. No fitted weights."""

from io import BytesIO
from threading import RLock
from types import SimpleNamespace as NS
from zipfile import ZipFile
import pytest
from PIL import Image
import numpy as np
from radial.stream_folio import png, Folio

from equisymbol import line_capture as lc, stream_camera as sc
from equisymbol import turn_reader as body
from equisymbol.reading_session import _Fixed
from research.stream_camera import emit, seal


def canvas():
    im = Image.new("RGB", (12, 8), "white")
    im.putpixel((4, 2), (4, 3, 201))
    im.putpixel((8, 6), (237, 23, 21))
    return im


def frame(im):
    # First symbol is recognized. The second has no registered code.
    index = lc.symbols()[2].index("g")
    return lc.to_reading(
        im, [(0, 1, 6, 7, index, 0), (3, 7, 4, 8, 0, 1), (6, 1, 12, 8, -1, 0)]
    )


class Eye:
    def read(self, images):
        for im in images:
            yield lc.Block(frame(im), None, ())


class Sequence:
    def __init__(self, engine, tape):
        self.engine = engine
        self.page = NS(n=len(tape), field=_Fixed(tape, tape))
        self.count = 0

    def ask(self, q):
        field = self.page.field
        p = field.stream(1, 3, proposed=True)
        a = body.Answer(field.stream(1, 3), p, None, 1, 3, field.region(1, 3), 0.9, 0.1)
        self.count += 1
        return body.Step(
            a,
            len(q),
            len(q),
            self.count,
            False,
            None,
            None,
            (),
            NS(original=field, question=q),
        )

    def reset(self):
        self.count = 0


def reader():
    base = NS(lock=RLock(), mode="words", words=range(8), system=None)
    base.open = lambda tape, control: Sequence(base, tape)
    return sc.Reader.load(shared=base, sensor=Eye())


def test_images_keep_every_source_cut():
    e = reader()
    image = canvas()
    observed = e.read(image)
    assert len(observed) == 3 and observed.inserted == (1,)
    src, view = observed.packets()
    assert view.characters == ("g", " ", None) and len(src.unidentified) == 3
    assert not src.corrections and not view.corrections
    assert src.ink.cells[-1] == view.ink.cells[-1]
    assert src.ink.cells[0] != view.ink.cells[0]
    assert not sc.picture(src.payload) and not sc.picture([3])
    assert sc.picture(png(image)) and sc.picture(image)
    assert not sc.picture("plain") and not sc.picture(observed.source)
    session = e.open(observed)
    for n, q in enumerate((png(image), image, observed, observed.visual), 1):
        result = session.ask(q)
        assert result.output.boxes == [[3, 7, 4, 8], [6, 1, 12, 8]]
        assert result.output.visible == Folio(view.ink.cells[1:])
        assert result.output.source == Folio(src.ink.cells[1:])
        assert result.turns == session.count == n
    session.reset()
    assert session.count == 0 and session.last_picture is None
    assert e.open(view.ink).observed is None


@pytest.mark.parametrize("slot,bad", [(0, -1), (2, 13), (4, -2), (4, 0), (5, 1)])
def test_reject_damaged_geometry(slot, bad):
    rec = frame(canvas())
    rec.cuts[0, slot] = bad
    with pytest.raises(ValueError):
        sc.Observation.from_reading(rec)


def test_two_turn_roundtrip():
    blob = png(canvas())
    row = dict(id="id", ordinal=0)
    mem = BytesIO()
    data = {}

    def put(x, small=False):
        h = emit.c.digest(x)
        data[h] = x
        return h

    requests = row, "phone", "stream", blob, [blob, blob]
    reply = emit.run_case(reader(), *requests, put, lambda: None)
    with ZipFile(mem, "w") as z:
        for k, v in data.items():
            z.writestr(k, v)
    with ZipFile(mem) as z:
        p = seal.Packets(z)
        p.run(requests, reply, [])
        assert p.keys == set(data) and p.n["checked_cuts"] == 4
        reply["events"][1]["boxes"][0][2] += 1
        with pytest.raises(AssertionError):
            p.run(requests, reply, [])


def test_failed_question_blocks_future_turns():
    blob = png(canvas())
    f = emit.run_case(
        reader(),
        dict(id="a", ordinal=0),
        "page",
        "stream",
        blob,
        [None, blob],
        None,
        lambda: None,
    )
    assert [v["stop"] for v in f["events"]] == ["unavailable", "unavailable"]


def test_bounds_reject_reshaped_capture():
    raw = np.array([[0, 1, 12, 9]], "<i4").tobytes()
    with pytest.raises(AssertionError):
        seal.bounds(raw, 1, canvas())
