"""Exercise the full replay and the public re-entry API without fitted assets."""

from collections import Counter
import numpy as np
import torch

from radial import glyph_law
from research.glyph_law.tilt import replay as r
from radial.ilm.surfaces import SurfacePen

page, net, steps = r.page, r.net, r.steps


def drawing(seed):
    return page.square(np.random.default_rng(seed).integers(0, 256, 256, dtype=np.uint8).tobytes())


def event(start=None, size=1):
    if start is None:
        return steps.Event(net.HALT, 0, None, None, None, None, 0, None, 0)
    return steps.Event(net.LIFT, 0, None, start, start + size - 1, 0, 1, None, 1)


def test_count_all_select_first():
    c = Counter()
    r.eligibility(None, c)
    x, y = drawing(1), drawing(2)
    blank = page.square(bytes(256))
    dark = page.square(bytes([255] * 256))
    prompt = page.Page.query(page.Folio((x, blank, dark, x, y, y)))
    emission = steps.Emission((event(2, 4), event(2, 6), event(2, 6), event()), "eos")
    sample = page.Answer.render(prompt, emission)
    assert r.eligibility(sample, c) == (1, 2)
    assert c == dict(
        unavailable=1,
        possible_intervals=3,
        adjacent=7,
        adjacent_aliased=3,
        adjacent_distinguished=4,
        eligible=1,
    )
    pending = page.Answer.render(prompt, steps.Emission((event(2, 6),), "limit"))
    assert r.eligibility(pending, c) is None
    assert c["ineligible"] == 1 and c["possible_intervals"] == 3


@torch.inference_mode()
def test_public_edited_reentry(monkeypatch):
    torch.manual_seed(6537)
    monkeypatch.setattr(page.visual, "embed", lambda eye, v: torch.zeros(len(v), 128))
    cfg = net.Configuration(
        page=net.Page(channels=12, heads=2, hidden=56, depth=1, groups=12),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=48,
        distance=8,
    )
    w = net.Writer(
        cfg, canvas=glyph_law.Shared(torch.randint(256, (515, 256), dtype=torch.uint8))
    ).eval()
    pen = object.__new__(SurfacePen)
    pen.mode = "shared"
    pen.card = dict(weights="unused")
    pen.writer = page.Writer(torch.nn.Identity().eval(), w, {})
    normal = r.Continuation(pen)
    pipes = normal, r.order.tilt(normal)
    q = page.Folio((drawing(13),))
    strip = page.Folio(tuple(drawing(i) for i in range(7)))
    query = page.Page.query(q, passage=strip)
    assert r.prepare(page.Page.query(q)) == (q, None)
    assert r.prepare(query) == (q, strip)
    prefix = (page.Fragment(q, True), page.FIELD, page.Fragment(q), page.FIND, page.Fragment(strip))
    sample = r.Choice(query, prefix, 4, 1, 0, "x", r.source_key(query))
    result = r.one(sample, pipes, True)
    totals = r.summarize([result])
    assert totals["n"] == 1 and totals["api"]["calls"] == 12
    assert r.eligible(totals)
    assert not r.eligible(r.summarize([]))
    for edit in ("exchange", "reverse"):
        assert not result["effects"]["ordinary_" + edit]["tv"]
        assert result["effects"]["tilted_" + edit]["view"] > 0
