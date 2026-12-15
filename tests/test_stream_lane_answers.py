from io import BytesIO
from zipfile import ZipFile
import numpy as np
import torch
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
