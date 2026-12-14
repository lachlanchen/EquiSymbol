from types import SimpleNamespace
from collections import Counter
import json
import pytest
import torch

from research import emit_stream_written_answers as logs
from research import stream_written_cases as prompts
from radial import stream_written_page as pages, stream_visible_reply as net
from radial.stream_written_cache import CameraCache
from radial.stream_visible_steps import Emission
from test_stream_written_page import Sensor, tiny, glyphs, action


def test_ordinary_signatures():
    a = prompts.page_for("z", 4, glyphs())
    b = prompts.page_for("j", 5, glyphs(), glyphs())
    c = prompts.Question("n", 5, None, 4097)
    requests = [c, b, a, a, b]
    assert list(logs.batch(requests)) == [[2, 3], [1, 4]]
    torch.manual_seed(2007)
    eye = Sensor().eval().requires_grad_(False)
    writer = pages.Writer(eye, tiny().eval())
    rows = list(logs.compose(requests, writer, CameraCache(eye), None, None, None))
    assert len(rows) == len(requests) and not rows[0]["call"]
    counts = Counter()
    for q, out in zip(requests[1:], rows[1:], strict=True):
        assert q.uid == out["uid"] and not out["visit"] and not out["continuation"]
        real = logs.record.read(q.page, json.loads(json.dumps(out["call"])))
        logs.tally(counts, out["call"])
        assert len(real.decisions.events) <= q.limit
    assert counts["observed"] == 4
    with pytest.raises(ValueError):
        list(logs.sweep.verify("any", [a], {"any": [logs.sweep.identify("any", b)]}))


def test_library_reached_only_after_a_real_lookup(monkeypatch):
    q = prompts.page_for("c", 8, glyphs())
    data = prompts.Sources(SimpleNamespace())

    class Shelf:
        identity = "branch-a"

        def __init__(self):
            self.seen = []

        def lookup(self, key, field):
            self.seen.append((key, field))
            return None

    db = Shelf()
    wanted = (action(net.FIND), action(net.DRAW), action(net.BREAK), action(net.DRAW), action(net.HALT))
    full = pages.Answer.render(q.page, Emission(wanted, "eos"))
    short = pages.Answer.render(q.page, Emission(wanted[:-1], "limit"))
    empty = pages.Answer.render(q.page, Emission((action(net.HALT),), "eos"))
    monkeypatch.setattr(prompts, "interpret", lambda *a, **kw: SimpleNamespace(names=("X", "Y")))
    data.joint = SimpleNamespace(known=None)
    for answer in [empty, short]:
        seen, following = data.retrieve(q, answer, None, db)
        assert seen["status"] in ("no_request", "unreadable") and following is None
    assert not db.seen
    seen, following = data.retrieve(q, full, None, db)
    assert db.seen == [("X", "Y")] and seen["status"] == "absent" and following is None


def test_control_limit_and_coordinate_transport():
    from research import emit_stream_written_controls as ctrl
    from radial.stream_edges import Edges
    from radial.stream_folio import Glyph, Folio

    a = prompts.page_for("small", 48, glyphs(), glyphs())
    large = Folio((Glyph(1, 1, b"zzzz"),) * 959)
    b = prompts.page_for("big", 48, glyphs(), large)

    class Selector:
        def predict(self, data, raw):
            assert raw and len(data) == 1
            ask, doc = data[0]
            assert not any(g.text for g in ask.cells + doc.cells)
            point = Edges(1, 1)
            return [
                SimpleNamespace(
                    edges=point.pack(),
                    left=point.left,
                    visual=point.subset(doc),
                    probability=0.3,
                    runner_up=0.21,
                )
            ]

    results = ctrl.select(Selector(), [b, a])
    assert results[0]["output"] is None and results[1]["n"] == 4
    info = results[1]["output"]
    assert ctrl.readback(glyphs(), info) == glyphs().take([1]).strip_labels()
    with pytest.raises(ValueError):
        ctrl.readback(glyphs().take([1, 0]), info)
