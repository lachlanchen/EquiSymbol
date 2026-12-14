from itertools import combinations
from io import BytesIO
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch
from radial import stream_run_camera as cam
from radial.stream_folio import Folio, Glyph, png


def test_prefix_scores_equal_all_legal_partitions():
    rng = np.random.default_rng(211214)
    for w in range(4, 17):
        for k in range(1, min(6, w)):
            for m in range(1, 4):
                if w < (k + 1) * m:
                    continue
                grid = rng.integers(-3, 5, (k, w - 1)).astype(float)

                def score(x):
                    return sum(grid[i, j - 1] for i, j in enumerate(x))

                legal = [x for x in combinations(range(1, w), k) if min(np.diff((0, *x, w))) >= m]
                ref = max(legal, key=lambda x: (score(x), tuple(-j for j in reversed(x))))
                assert cam.ordered(grid, m) == ref
    for bad in (np.zeros((2, 2)), np.zeros((0, 4)), np.array([[np.nan]])):
        with pytest.raises(ValueError):
            cam.ordered(bad, 2)


def test_all_classes_seams_and_bootstrap_rank():
    for c in range(1, 15):
        n, v = cam.decode(c)
        assert c == cam.label(n, v)
    for a in ([], [-1.0], [np.nan]):
        with pytest.raises(ValueError):
            cam.rank_cutoff(a)
    q = np.linspace(0, 1, 3001)
    assert cam.rank_cutoff([0.1, 0.2]) == 0.8 and sum(q > cam.rank_cutoff(q)) == 3
    assert sum(np.ones(2000) > cam.rank_cutoff(np.ones(2000))) == 0


def test_transpose_exchanges_axis_counts_and_order_maps():
    torch.manual_seed(25)
    model = cam.Runs().eval()
    assert sum(p.numel() for p in model.parameters()) < 350000
    x = torch.randint(0, 255, (14, 2, 48, 192), dtype=torch.uint8)
    z = torch.linspace(-2.0, 2.0, 14)
    logits, g = model(x, z)
    m, t = model(x.flip(1), -z)
    torch.testing.assert_close(logits[:, 1:8], m[:, 8:])
    torch.testing.assert_close(logits[:, 8:], m[:, 1:8])
    torch.testing.assert_close(g, t.flip(1))
    k = torch.arange(1, 15)
    p = cam.Runs.positions(g, k)
    r = cam.Runs.positions(t, (k - 1 + 7) % 14 + 1)
    torch.testing.assert_close(p, r)
    assert p.shape == (14, 7, 48)
    (logits.square().mean() + p.square().mean()).backward()
    assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in model.parameters())


@pytest.mark.parametrize("vertical", [False, True])
def test_cut_retains_original_image_through_visible_and_indexed_channels(vertical):
    rng = np.random.default_rng(314159)
    raw = rng.integers(0, 256, (47, 101, 4), dtype=np.uint8)
    raw[:, 35:43, 3] = 0
    if vertical:
        raw = np.transpose(raw, (1, 0, 2))
    src = Image.fromarray(raw)

    class Oracle:
        threshold = 0.99
        digest = "fixture"

        def plan(self, image):
            return cam.Plan(int(vertical), 3, 0.998, (16, 63))

    base = cam.Capture(
        SimpleNamespace(probability=lambda x: 0.0, threshold=0.8, weight_sha="fixture"), 19
    )
    engine = cam.RunInput(base, Oracle())
    data = png(src)
    pack = engine.inspect(data)
    assert pack.index[0]["mode"] == "run"
    s = pack.visual
    assert len(s) == 3
    wire = Folio.join(list(s.pages()))
    assert wire == s
    points = s.pointers([2, 0, 1])
    assert s.dereference(*points)[0] == s.take([2, 0, 1])
    assert cam.join(wire, vertical).tobytes() == src.tobytes()
    x = engine.inspect(s, Glyph.from_image(src), data)
    assert len(x.visual) == 7
    assert all(g.text is None for g in s.cells)


def test_whole_precedence_decline_and_blank(monkeypatch):
    # The whole-sign sensor always has priority, even at high run confidence.
    x = np.full((128, 72, 4), 255, dtype=np.uint8)
    x[13:20, 30:37, :3] = 0
    im = Image.fromarray(x)
    q = SimpleNamespace(probability=lambda x: 1.0, threshold=0.8, weight_sha="fixture")
    layer = cam.Reader(cam.Runs().eval(), 1.0, "fixture")
    engine = cam.RunInput(cam.Capture(q, 19), layer)
    raw = png(im)
    page, meta = engine.part(raw)
    assert meta["mode"] == "whole" and len(page) == 1 and meta["run_probability"] is None
    q.probability = lambda x: 0.0
    monkeypatch.setattr(cam.GlyphInput, "part", lambda self, x: (page, {"mode": "fallback"}))
    assert engine.part(raw)[1]["mode"] == "fallback"
    assert layer.plan(Image.new("RGBA", (24, 36), "white")).count == 0
    buf = BytesIO()
    im.save(buf, "PNG")
    assert np.array_equal(cam.plane(cam.original(buf.getvalue())), x[:, :, 0])


def test_native_seam_avoids_stroke():
    g = np.full((30, 120), 255, dtype=np.uint8)
    g[4:24, 20:53] = 0
    g[3:28, 70:104] = 0
    x = np.arange(cam.S) * 120 / cam.S
    q = -((x - 50) ** 2) / 20
    assert 53 <= cam.boundaries(g, False, q[None])[0] <= 70
    for cuts in ((0,), (120,), (8, 8), (73, 65), (None,)):
        with pytest.raises(ValueError):
            cam.rectangles((120, 30), False, cuts)
