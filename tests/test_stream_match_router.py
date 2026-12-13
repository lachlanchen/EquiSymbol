import math
from types import SimpleNamespace
import pytest
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_codec import V
from radial.stream_match_router import (
    OLD,
    NEW,
    CHANNELS,
    Router,
    Routed,
    cosine,
    fields,
    mix,
    prompt,
    statement,
)
from radial.stream_interleaved import Occurrences
from research.train_stream_match_router import prepare, likelihood, WIDTH, sha


def example():
    torch.manual_seed(91)
    x = torch.randn(2, 6, CHANNELS)
    idx = torch.tensor([[2, 3, 9, 11, 18, 25, 27], [4, 5, 9, 17, 23, 0, 0]])
    pos = torch.tensor([[3, 2, 4, 0, 1, 0, 5], [0, 0, 1, 2, 5, 0, 0]])
    return x, Routed(idx, idx.ne(0), pos, x[:, :, :OLD], x[:, :, OLD:], Router())


def test_ends_are_unmodified():
    x, m = example()
    a, b, w = m.components()
    assert torch.all((w >= 0.01) & (w <= 0.99))
    torch.testing.assert_close(m.retrieval().sum(-1), torch.ones_like(w))
    for val, view, baseline in ((0, x[:, :, :OLD], a), (1, x[:, :, OLD : OLD + NEW], b)):
        orig = Occurrences(m.index, m.present, m.objects, view)
        m.retrieval = lambda: mix(a, b, torch.full_like(w, val))
        torch.testing.assert_close(m.retrieval(), baseline, rtol=0, atol=0)
        torch.testing.assert_close(m.cues(), orig.cues(), rtol=0, atol=0)


def test_past_only_including_positive_taps():
    x, m = example()
    start = m.cues().reshape(2, 7, 5, 7)
    mask = m.index[:, None, :] >= m.index[:, :, None]
    assert start.masked_select(mask[:, :, None]).eq(0).all()
    x[0, 5] = 4 * torch.randn_like(x[0, 5])
    now = m.cues().reshape_as(start)
    assert torch.equal(start[0, :6], now[0, :6])
    assert torch.equal(start[1], now[1])
    assert not torch.equal(start[0, 6], now[0, 6])
    x.zero_()
    assert m.retrieval()[..., -1].eq(1).all() and m.cues().eq(0).all()


def test_distinct_empty_views_have_their_own_null():
    x, m = example()
    x[0, 5, OLD:] = 0
    a, b, w = m.components()
    assert b[0, 6, -1] == 1 and b[0, 6, :-1].eq(0).all() and a[0, 6, :-1].sum() > 0
    for r in [a, b, m.retrieval()]:
        assert r[:, 0, -1].eq(1).all()
        assert r[1, -2:, -1].eq(1).all()
        assert r[1, :, :-1][:, -2:].eq(0).all()


def test_draw_cache_agrees_with_runtime():
    torch.manual_seed(91)
    z = torch.randn(35, CHANNELS)
    draws = torch.randint(0, len(z), (2, 17, WIDTH + 2))
    draws[:, :, -1] = 7
    draws[:, 3:, 9:-1] = -1
    x, pr = prepare(z, draws, chunk=7)
    for i in [0, 1]:
        for j in [0, 16]:
            d = draws[i, j]
            ids = torch.cat((d[1:-1].clamp_min(0), d[:1]))[None, :]
            t = torch.arange(1, WIDTH + 2)[None, :]
            keep = torch.cat((d[1:-1].ge(0), torch.tensor([True])))[None, :]
            memory = Routed(t, keep, ids, z[None, :, :OLD], z[None, :, OLD:], Router())
            a, b, w = memory.components()
            for r, p in zip([a, b], pr[i, j]):
                torch.testing.assert_close(r[0, -1, :WIDTH], p[:-1], atol=3e-6, rtol=1e-5)
                torch.testing.assert_close(r[0, -1, -1], p[-1], atol=3e-6, rtol=1e-5)
            torch.testing.assert_close(memory.compare(x[i, j]), w[0, -1])


def test_gradient_and_regret():
    p = torch.tensor([[0.5, 0.2, 0.3], [0.6, 0.3, 0.1]], dtype=torch.float64)
    r = torch.tensor([[0.1, 0.8, 0.1], [0.55, 0.05, 0.4]], dtype=p.dtype)
    h = torch.tensor([-20.0, 4.0], dtype=p.dtype, requires_grad=True)
    w = 0.01 + 0.98 * h.sigmoid()
    q = mix(p, r, w)
    y = torch.tensor([1, 0])
    likelihood(q, y).backward()
    a = torch.arange(2)
    d = (p[a, y] - r[a, y]) / q[a, y] * 0.98 * h.sigmoid() * (1 - h.sigmoid()) / 2
    torch.testing.assert_close(h.grad, d)
    assert (q >= 0.01 * torch.maximum(p, r)).all()
    assert ((-q.log() + torch.maximum(p, r).log()) <= math.log(100)).all()


def test_summaries_ignore_permutations_and_padding():
    torch.manual_seed(21)
    x = torch.randn(4, 1, CHANNELS)
    y = torch.randn(4, 18, CHANNELS)
    permitted = torch.rand(4, 1, 18) > 0.2
    i = torch.randperm(18)
    p, r = fields(x, y, permitted)
    z = statement(x, p, r)
    alt = statement(x, *fields(x, y[:, i], permitted[:, :, i]))
    padded = statement(x, *fields(x, F.pad(y, (0, 0, 0, 17), value=10.0), F.pad(permitted, (0, 17))))
    torch.testing.assert_close(z, alt)
    torch.testing.assert_close(z, padded)
    with pytest.raises(ValueError):
        cosine(x, y, permitted.float())


def test_combined_bank_preserves_language_and_pixel_address():
    x, _ = example()
    records = [SimpleNamespace(prompt=[0, V, 2, V + 1, 7, V], positions=[1, 3, 5], objects=[3, 2])]
    z = prompt(records, "cpu", x[0, :, :OLD], x[0, :, OLD:], None)
    assert z.tokens.tolist() == [records[0].prompt]
    m = z.occurrences
    assert m.objects.tolist() == [[0, 1, 0]]
    assert torch.equal(m.features[0], x[0, [3, 2], :OLD])
    p, r, w = m.components()
    assert w.eq(0.5).all()
    torch.testing.assert_close(m.retrieval(), (p + r) * 0.5)


def test_strict_weights(tmp_path):
    path = tmp_path / "net.safetensors"
    m = Router()
    save_file(m.state_dict(), path)
    pin = sha(path)
    recovered = Router.load(path, pin)
    assert not recovered.training
    assert all(torch.equal(a, b) for a, b in zip(m.parameters(), recovered.parameters()))
    path.write_bytes(b"corruption")
    with pytest.raises(ValueError):
        Router.load(path, pin)


def test_observer_preserves_reference_cues_and_uses_last_event():
    from research.emit_stream_match_router import diagnostics, diagnostic

    _, m = example()
    t, err = diagnostics(m)
    assert err.item() <= 1e-7
    assert diagnostic(t[0].tolist())["time"] == 27
    assert diagnostic(t[1].tolist())["images"] == 5
    m.present[:, 1:] = False
    a, err = diagnostics(m)
    row = diagnostic(a[1].tolist())
    assert row["images"] == 1 and row["preferred"] == [-1, -1, -1] and row["null"] == [1.0] * 3


def test_interval_and_decision_on_unequal_clusters():
    from research.grade_stream_match_router import paired, RULES, decision
    from research.check_stream_match_router import sample
    import numpy as np

    labels = list("ABBBCCDDDDDD")
    x = np.random.default_rng(123).integers(2, size=(len(labels), 7))
    result = paired(labels, x)
    np.testing.assert_equal(np.asarray([result[k]["interval"] for k in RULES[:-1]]), sample(labels, x))
    z = np.zeros_like(x)
    z[:, -1] = 1
    p = paired(labels, z)
    numbers = {k: int(k == "router") * 12 for k in RULES}
    row = dict(n=12, correct=dict(exact=numbers, all_three=numbers), router_minus=p)
    panels = {k: row for k in ("stust", "alphabet", "reading")}
    assert decision(panels)["eligible"] and decision(panels)["learned_contribution"]
    p["brush"]["interval"][0] = -0.015
    assert not decision(panels)["eligible"]
