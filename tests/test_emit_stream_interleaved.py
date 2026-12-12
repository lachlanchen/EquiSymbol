from itertools import islice
import numpy as np
from types import SimpleNamespace
import pytest
import torch

from radial.stream_codec import V, END, START
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_interleaved import Adapter
from radial.stream_atlas import normalize, luminance
from radial.stream_folio import Folio
from radial.stream_local_words import lexicon
from research.stream_mixed_material import language
from research.stream_interleaved_panel import Gallery, drawings, physical
from research.emit_stream_interleaved import emit, NAMES, nearest_only
from research.grade_stream_interleaved import join, recover, contrast, dashboard


def test_pairing_and_pixel_mass():
    torch.manual_seed(4)
    y = np.repeat(np.arange(45), 4)
    x = np.random.default_rng(5).integers(0, 256, (len(y), 28, 28), np.uint8)
    c, j = language()
    g = Gallery(j)
    messages = list(islice(drawings(x, y, g), 8))
    w = lexicon(c)
    rows, truth = zip(*(physical(j, g, m, w, i) for i, m in enumerate(messages)))
    src = np.stack([normalize(luminance(k)) for k, _ in g.entry])
    bank = torch.from_numpy(src).float().flatten(1)[:, 1120:1152] / 255.0
    engine = StreamLM(LanguageConfig(width=8, heads=2, kv=1, hidden=16, depth=1, context=512)).eval()
    engine.requires_grad_(False)
    system = SimpleNamespace(net=engine, codec=c, head=None)
    nearest = {s["id"]: s for s in nearest_only(rows, bank)}
    assert len(nearest) == len(rows)
    results = {}
    for k in NAMES:
        a = Adapter(engine.cfg, 32 if k in ("visual", "hidden") else 0).eval()
        answers, report = emit(k, system, a, rows, bank)
        assert report["requests"] == len(rows)
        assert report["feedback"] == (0 if k == "parent" else report["steps"])
        results[k] = answers
    scores = []
    exact = []
    for i, (entry, target) in enumerate(zip(rows, truth, strict=True)):
        images = Folio(tuple(g.get(k) for k in entry["objects"]))
        real = {}
        valid = {}
        for arm in NAMES:
            real[arm] = recover(j, images, entry, results[arm][i], arm)
            action = target["handles" if arm in ("handles", "parent") else "visual"]
            valid[arm] = recover(
                j,
                images,
                entry,
                dict(actions=list(action), stop="eos", basis=results[arm][i]["basis"]),
                arm,
            )
        exact.append(join(j, entry, images, target, valid, dict(nearest)))
        scores.append(join(j, entry, images, target, real, nearest))
    assert not nearest
    out = dashboard(exact)
    assert out["token_bound"]["total"] == 2 and out["token_bound"]["maximum"] == 2
    assert not out["admitted"]
    assert out["changes"]["all"]["hand"]["visual"]["both"] == 2
    assert out["scores"]["all"]["hand.different"]["arms"]["parent"]["whole"] == 2
    test = dashboard(scores)
    assert test["changes"]["all"]["hand"]["same_input_tokens"] == 2
    assert test["field"]["visual"]["max_delta"] < 1e-5
    bad = dict(actions=[START], stop="control", basis=None)
    assert recover(j, images, entry, bad, "parent")["stop"] == "control"
    with pytest.raises(ValueError):
        recover(j, images, entry, bad, "handles")
    with pytest.raises(ValueError):
        recover(j, images, entry, dict(actions=[V + 10_000, END], stop="eos"), "visual")


def test_sampling_unit_and_ties():
    h = contrast(["A", "A", "B"], [1, 0, -1])
    assert h["delta"] == 0 and h["families"] == 2 and h["interval"] == [-1.0, 0.5]
    z = contrast(["A"] * 4, [0, 0, 0, 0])
    assert z["interval"] == [0.0, 0.0]
