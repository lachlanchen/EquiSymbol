"""No fitted writers, corpus prompts or target texts needed."""

from pathlib import Path

import torch

from equisymbol.continuation import Continuation, History
from radial.ilm.language import Lens, Reply
from radial.ilm.tokens import vocabulary, Pieces
from radial.stream_folio import Folio
from research.glyph_law import reentry as check

m = check.native
p = m.pen


def event(v, i=0):
    return m.sampling.Event(
        v, -0.5, bytes([i]) * 256 if v == p.DRAW else None, None, None, None, 0, None, 0
    )


def pair(n):
    msg = "书 Water"
    q = dict(id="left", prompt=msg, tokens=[1, 2, *vocabulary().encode(msg), 3, 4])
    page = check.emit.external.page(q).page
    output = tuple(event(p.DRAW, i) for i in range(n)) + (event(p.HALT),)
    ans = m.Answer.render(page, m.sampling.Emission(output, "eos"))
    return q, dict(id=q["id"], reply=check.emit.external.record.write(page, ans))


def test_original_cut_preserves_last_decision():
    for n in (0, 3, 63, 64, 65):
        q, row = pair(n)
        obs = check.Observation.gpu(q, row)
        assert obs.stop == ("eos" if n < 64 else "limit")
        assert len(obs.history.visual) == min(n, 64)
        assert len(obs.trace) == min(n + 1, 64)
        if n:
            alt, info = check.swap_last(obs.history, set())
            assert alt is not None and not info["in_bank"]
            assert alt.events == obs.history.events
            assert alt.visual.cells[-1] != obs.history.visual.cells[-1]
            assert obs.history.through(1).events == ("stamp",)


class Pen:
    """Emit a short sequence of numbers for checking the handoff."""

    def write(self, q, source, **config):
        n = len(config.get("boundaries", {}).get("events", []))
        events = tuple(event(p.DRAW, i) for i in range(n, 7)) + (event(p.HALT),)
        a = m.Answer.render(m.Page.query(q), m.sampling.Emission(events, "eos"))
        return Reply(
            a.cells,
            Lens((None,) * len(a.cells)),
            "eos",
            tuple(dict(action="draw", step=i) for i in range(len(a.cells))),
            trace=dict(boundaries=m.boundary(a.parts), events=a.trace(), weights="fixture"),
        )


def test_round_trip(tmp_path, monkeypatch):
    q, row = pair(7)
    pipeline = Continuation(Pen())

    def command(arm, pin, source, saved, expected, target):
        assert isinstance(source, Path) and source.exists()
        s = History.load(saved)
        assert len(s.events) == 4
        assert len(expected.trace) == 4
        return dict(correct=True, wall=1.0)

    monkeypatch.setattr(check, "command", command)
    a = check.item(pipeline, "dense", "fixture", tmp_path, q, dict(index=0), row, set(), None)
    b = a["outcomes"]
    assert b["cross_device"]["exact"] and b["uncached"]["exact"] and b["reentry"]["exact"]
    assert b["edit"]["index"] == 3 and not b["edit"]["next_changed"]
    assert b["text"] and b["tokens"] and b["fresh"]
    assert Pieces.native(q["tokens"][2:-2]).text == q["prompt"]
    assert check.aggregate([a])["command"]["n"] == 1
    log = tmp_path / "test.jsonl.gz"
    assert list(check.load_rows(log, check.save_rows(log, [a]))) == [a]


def test_changed_address_tied_pixels():
    h = History(Folio((m.square(bytes(256)),)), (1,))
    a, b = [check.Observation(h, "limit", [dict(verb=p.LIFT, begin=i, end=i)]) for i in (2, 3)]
    assert not a.same_first(b)
    assert a.compare(b) == dict(physical=True, exact=False)
    assert check.swap_last(h, set()) == (None, None)


def test_probe_coverage(tmp_path):
    probe = check.Probe()
    q, r = pair(3)
    obs = check.Observation.gpu(q, r)
    with torch.inference_mode():
        for i in range(4):
            t = torch.full((1, 1, 256), i / 255)
            probe(None, (t,), t)
    probe.annotate(obs)
    stats = probe.store(tmp_path / "vectors.safetensors")
    assert stats["n"] == 4 and stats["draws"] == 3
