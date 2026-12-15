from io import BytesIO
from zipfile import ZipFile
import numpy as np
import torch
import pytest
from radial.stream_folio import Glyph, Folio
from research import emit_stream_lanes as g
from research.replay_stream_lanes import verify


@torch.no_grad()
def test_paired_physical_certificates():
    gen = np.random.default_rng(772)
    torch.manual_seed(123)
    ink = [Glyph(14, 23, gen.bytes(14 * 23 * 4)) for _ in range(32)]
    pairs = []
    for u, (q, p) in enumerate([(5, 21), (2, 1), (3, 100)]):
        pairs.append(
            (
                dict(sizes=[q, p], view="erased" if u == 1 else "mixed"),
                Folio(tuple(ink[:q])),
                Folio(tuple((ink * 4)[:p])),
            )
        )
    nets = {k: g.Reader(g.Selector("shift").eval().requires_grad_(False)) for k in g.ARMS}
    mirrors = {k: g.lanes.reader().requires_grad_(False).eval() for k in g.ARMS}
    for k in nets:
        mirrors[k].load_state_dict(nets[k].layer.state_dict(), strict=True)
    scores = BytesIO()
    seen = set()
    out = BytesIO()
    with ZipFile(out, "w") as z:
        rows = g.evaluate(nets, mirrors, pairs, z, scores, seen)
    assert len(rows) == 3
    with ZipFile(out) as z:
        assert set(z.namelist()) == seen
        for r, (_, q, p) in zip(rows, pairs):
            idx = g.legal(len(p))
            assert list(idx) == [
                i * 96 + j - i for i in range(len(p)) for j in range(i, min(i + 96, len(p)))
            ]
            for arm, m in r["answers"].items():
                scores.seek(m["begin"])
                grid = np.frombuffer(scores.read(m["span_count"] * 4 * 4), "<f4").reshape(4, -1)
                assert verify(grid, p, m, z, set())[1] < 1e-12
                x = torch.from_numpy(grid.astype(float))
                merged = x.softmax(-1).mean(0)
                assert abs(float(merged.sum()) - 1) < 1e-12
                winner = merged.argmax().item()
                assert m["details"]["pooled"] == winner
                assert len(m["returns"]) == 5
                chosen = m["returns"][-1]
                assert abs(chosen["probability"] - merged[winner].item()) < 1e-10
                assert chosen["left"] * 96 + chosen["length"] - 1 == idx[winner]
                for saved in m["returns"]:
                    assert g.sha256(z.read(saved["rgba"])).hexdigest() == saved["rgba"]
                    assert p.take(range(saved["left"], saved["right"])).fingerprint == saved["picture"]
                if len(p) == 1:
                    assert m["details"]["certified"]


def test_pooled_delivery():
    from radial.quote_lanes import Integrated
    from research.time_stream_lanes import span

    torch.manual_seed(77091)
    gen = np.random.default_rng(213)
    ink = [Glyph(16, 16, gen.bytes(16 * 16 * 4)) for _ in range(30)]
    q, p = Folio(tuple(ink[:6])), Folio(tuple(ink[5:]))
    m = g.lanes.reader().eval().requires_grad_(False)
    w = Integrated(m)
    assert [a.field.origin for a in w.executors] == list(range(4))
    expected = [(id(x), x.data_ptr()) for x in m.parameters()]
    assert all([(id(t), t.data_ptr()) for t in s.parameters()] == expected for s in w.executors)
    v = w.observe([(q, p)])
    x = torch.stack([net(v.page, v.bank) for net in w.executors]).double().softmax(-1).mean(0)
    out = w.select(q, p)
    assert x.max().item() == pytest.approx(out.probability, abs=1e-9)
    assert (out.start + len(q)) * 96 + out.stop - out.start - 1 == x.argmax().item()
    assert span(out) == span(w.select(q, p, w.page(p)))


def test_metrics():
    from research.grade_stream_lanes import metrics, measures

    a = metrics(np.array([[2.0, 1.0], [3.0, 1.0], [1.0, 2.0], [2.0, 0.0]]), [0])
    b = metrics(np.array([[1.0, 2.0]] * 4), [0])
    assert a["hits"] == [1, 1, 0, 1, 1] and a["changed"]
    assert b["hits"] == [0] * 5 and b["all_same_miss"]
    rows = [dict(article=f, metrics=dict(lanes=a, more=b)) for f in ["x", "x", "y"]]
    z = measures(rows)
    assert z["articles"] == 2 and z["contrasts"]["exact"]["interval"] == [1.0, 1.0]
    assert z["contrasts"]["fewer_disagreements"]["losses"] == 3
