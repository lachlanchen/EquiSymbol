"""Validate the reply audit without CoQA examples, weights or reference files."""

from types import SimpleNamespace
import io
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from equisymbol import turn_reader as api
from radial.ilm.paper import BookInput
from radial.stream_folio import Folio, Glyph
from research.turn_memory import emit as e, seal as proof


def fixture(out, n=17):
    h = np.zeros(api.EXTRAS, dtype="<f4")
    h[0] = 6 if out == "page" else 0
    h[-7] = -1
    h[-6] = 1
    h[4] = 2
    a = np.arange(n)
    x = np.stack(
        (a, np.full(n, -np.log(n)), np.full(n, -np.log(n)), np.zeros(n)), 1
    ).astype("<f4")
    views = [(h, x)]
    w = api.ws.m.windows(n, 2)
    p = np.exp(a.astype("d") - n)
    p /= p.sum()
    v = api.decision(w, views, p)
    return views, p, v


@pytest.mark.parametrize("out", ["page", "bank"])
def test_physical_and_temporal_closure(out):
    views, p, v = fixture(out)
    register = BookInput("trained").stream("abcdefgh").blind().visual.strip_labels()
    page = Image.new("RGBA", (len(p) * 5, 5), (127, 191, 195, 255))
    boxes = [[j * 5, 0, j * 5 + 5, 5] for j in range(len(p))]
    if out == "page":
        assert v.word is None
        cut = boxes[v.left : v.right]
        a = Folio(tuple(Glyph.from_image(page.crop(x)) for x in cut))
        b = Folio(register.cells[:1])
    else:
        assert v.word == 3
        cut = None
        a = b = Folio(register.cells[3:4])
    answer = api.Answer(a, b, v.word, v.left, v.right, cut, v.probability, v.bank_mass)
    step = api.Step(answer, 2, 2, 2, False, v.location, v.change, views, None)
    mem = io.BytesIO()
    with ZipFile(mem, "w") as z:
        r = e.record(step, *answer.packets(), e.Payloads(z))
    r.update(n=len(p), mode="clean")
    bank = [r["display"]] * 8
    mat = np.column_stack([boxes, np.zeros((len(p), 2), np.int32)]).astype("<i4")
    positions = proof.matrix(mat.tobytes(), len(p), page, register.cells)
    with ZipFile(mem, "r") as z:

        def parse(k):
            return api.Carrier.receive(api.lexicon(), z.read(k))

        assert proof.pixels(r, parse, bank, register.cells, None, page, positions) == 1
        assert np.allclose(proof.replay("motion", r, z.read, p), v.location)
        with pytest.raises(AssertionError):
            proof.replay("motion", r, z.read, p[::-1])
        if out == "page":
            with pytest.raises(AssertionError):
                proof.pixels(
                    r,
                    parse,
                    bank,
                    register.cells,
                    None,
                    Image.new("RGBA", page.size),
                    positions,
                )
            m = positions.copy()
            m[:, 4] = 1
            with pytest.raises(AssertionError):
                proof.pixels(r, parse, bank, register.cells, None, page, m)
        else:
            with pytest.raises(AssertionError):
                proof.pixels(r, parse, ["0" * 64] * 8, register.cells, None, None, None)


def test_omission_persists_in_clock(monkeypatch):
    meta = dict(index=7, domain="demo", prior=False)
    monkeypatch.setattr(
        e, "cases", lambda mode: [(meta, 7, None, ("a", "b")) for _ in range(200)]
    )
    monkeypatch.setattr(e, "sync", lambda: None)
    # No attempt was possible. Such a release must fail wholesale.
    with pytest.raises(AssertionError):
        list(e.streams(SimpleNamespace(mode="archive"), "archive", None, {}))
