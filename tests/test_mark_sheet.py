from types import SimpleNamespace
import pytest
import numpy as np
import torch
from equisymbol import mark_sheet as ms
from equisymbol import reading_session
from equisymbol import turn_reader as r


@pytest.fixture(autouse=True)
def stable():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(726891)
        yield


@pytest.mark.parametrize(
    "n,d,k,b",
    [(1, 64, 64, 1), (31, 203, 193, 73), (128, 3, 3, 2), (1024, 256, 2051, 1024)],
)
def test_summary(n, d, k, b):
    x = torch.randn(n, d)
    keys = torch.randn(k, d)
    # A tie in distinct parts of the alphabet. Keep the first exactly.
    x[0].zero_()
    x[0, 0] = 1.0
    keys[0, 0] = keys[-1, 0] = 1000.0
    values = torch.randn(k, 83)
    gaps = torch.arange(n) % 7 == 2
    ids = torch.arange(k) * 2
    query = torch.tensor([0, k - 1, 0, k - 1, 1, 1])
    keep = torch.tensor([True, True, False, False, True, True])
    a = ms.summarize(x, keys, 6.0, ids, gaps, 0.6, b)
    controls, mode, _ = ms.sequential(
        x, keys, values, 6.0, ids, gaps, query, keep, 0.6, b
    )
    assert a.winner[0] == 0 and torch.equal(a.winner, mode)
    assert torch.equal(controls, a.match(keys, 6.0, gaps, query, keep))
    assert a.nbytes == n * (4 * (d + 5) + 8)
    assert (a.display[1, gaps] == 0).all()
    assert (controls[3:][~keep] == 0).all()


class Lens(reading_session._PageReader):
    def __init__(self):
        self.keys = torch.randn(1643, 16)
        self.values = torch.randn(1643, 13)
        self.space = SimpleNamespace(slots=torch.arange(1643))
        self.calls = 0
        self.contraction = ms.sequential
        self.eye = SimpleNamespace(key=self.encode)
        self.device = torch.device("cpu")
        self.scale = 2.0

    def encode(self, x):
        self.calls += 1
        return x[:, :16].contiguous()


@pytest.mark.parametrize("cached", [False, True])
def test_typed_photographic_blocks(cached):
    lens = Lens()
    n = ms.MAX_VECTORS * 2 + 17
    x = torch.randn(n, 24)
    g = torch.arange(n) % 10 == 2
    view = ms._View(lens, ms._Field(x, g) if cached else None)
    for t in (1, 3, 37, 45):
        k = torch.arange(t) % 5 != 0
        q = torch.arange(t) % 11
        a, b, _ = lens._moments(x, g, q, k, True)
        v, w, empty = view._moments(x, g, q, k, True)
        assert empty is None
        assert np.array_equal(a, v) and torch.equal(b, w)
        # A caller can edit the returned evidence without changing the next read.
        v[:] = 0.0
    assert lens.calls == (15 if cached else 24)
    if cached:
        with pytest.raises(ValueError):
            view._moments(x.clone(), g, q, k, True)
        with pytest.raises(ValueError):
            view._moments(x, g.clone(), q, k, True)
    with pytest.raises(ValueError):
        view._moments(x, g, q, k, False)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError):
        view._moments(x, g, q, k, True)


def test_separate_documents(monkeypatch):
    base = object.__new__(r.Reader)
    base.mode = "motion"
    base.gap = base.words = ()
    base.system = Lens()
    import threading

    base.lock = threading.RLock()

    def photo(system, source):
        return SimpleNamespace(
            photo=True, system=system, data=(None, None, None, *source)
        )

    monkeypatch.setattr(r, "Page", photo)
    source = torch.zeros(20, dtype=torch.bool), torch.randn(20, 24)
    m = ms.Reader(base)
    p, q = m.open(source), m.open(source)
    assert p.page.system is not q.page.system and m.lock is base.lock
    eye = p.page.system
    eye._moments(source[1], source[0], torch.tensor([1]), torch.tensor([True]), True)
    assert ms.retained_bytes(p) > 0 and ms.retained_bytes(q) == 0
    assert m.system._field is None
    with pytest.raises(ValueError):
        ms.Reader(m)
    with pytest.raises(ValueError):
        ms.summarize(torch.empty(0, 16), base.system.keys, 1.0, None, None)
