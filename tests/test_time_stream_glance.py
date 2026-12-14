from collections import defaultdict

import numpy as np
import torch

from radial.stream_typebank import Encoder
from radial.stream_shaping import Shaper
from radial.stream_visual_quotation import Quoter
from radial.stream_unlabelled_reader import Reader
from research import time_stream_glance as trial


def test_page_cache_no_turn_or_response():
    torch.manual_seed(542)
    reader = Reader(Quoter("pages").eval().requires_grad_(False), Encoder().eval().requires_grad_(False))
    engine = Shaper()
    p = engine("五回同語，五回異語。").cells
    q = engine("同語？ABBA").cells
    mem, size = trial.memory_for("pages", reader, p)
    assert size > 0 and set(mem) == {trial.native.key(g) for g in p.cells}
    for question in [q, p, p.take([0])]:
        a = trial.cached(reader, question, p, mem)
        b = reader.observe([(question, p)])
        assert torch.allclose(a.bank, b.bank, atol=5.0e-4)
        for key in ("source", "layout", "sizes"):
            assert torch.equal(getattr(a.page, key), getattr(b.page, key))
        r = reader.choose([(question, p)], a)[0]
        assert r.visual == p.take(range(r.left, r.left + len(r.visual)))
    old = mem.copy()
    trial.cached(reader, q, p, mem)
    assert all(np.array_equal(v, mem[k]) for k, v in old.items())


def test_latency_accounting():
    observations = []
    cycles = []
    factors = {"pages/plain": 10, "shift/plain": 4, "native/plain": 1, "pages/cache": 5}
    counts = defaultdict(int)
    for label, t in factors.items():
        a, b = label.split("/")
        for iteration in range(6):
            cycles.append(dict(arm=label, round=iteration, cache_ns=7, peak_visible_bytes=128))
            for idx in range(64):
                observations.append(
                    dict(
                        arm=a,
                        mode=b,
                        index=idx,
                        wire=idx,
                        match=True,
                        iteration=iteration,
                        language="zh" if idx % 2 else "en",
                        ns=t * 1_000_000 if iteration else 500_000_000,
                    )
                )
                counts[label] += 1
    x = trial.summary(observations, list(factors), cycles)
    assert x["shift/plain"]["vs_pages"] == 2.5 and x["native/plain"]["vs_pages"] == 10.0
    assert x["shift/plain"]["p50_ms"] == 4 and x["pages/cache"]["median_sweep_ns"] == 320000000
    assert set(counts.values()) == {384}


def test_typed_examples():
    for tag, (question, passage) in trial.EXAMPLES.items():
        glyphs = Shaper()(passage)
        q = Shaper()(question)
        assert max(len(q.cells), len(glyphs.cells)) <= 96
        assert trial.unpack(trial.sheet(glyphs.cells)) == glyphs.cells
