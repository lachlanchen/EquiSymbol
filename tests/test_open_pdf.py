"""Check placement, replay and expiry using real pages without a GPU."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace as Obj
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from PIL import Image
import numpy as np
import torch
import pytest

from equisymbol.document_eye import open_pdf as pdf, pages, library, loan, room


def document(*colors):
    frames = [Image.new("RGB", (180, 200), v) for v in colors]
    buf = BytesIO()
    frames[0].save(buf, "PDF", save_all=True, append_images=frames[1:], resolution=72)
    return buf.getvalue()


class Linear(torch.nn.Module):
    config = Obj()

    def __init__(self):
        super().__init__()
        self.x = torch.nn.Parameter(torch.tensor(4.0))
        self.register_buffer("bias", torch.tensor(1.0))
        self.rope_deltas = None

    def forward(self, *, x, use_cache, error=False):
        self.rope_deltas = object()
        if error:
            raise ValueError("simulated error")
        return self.x * x + self.bias


def encoder():
    host = Linear().eval().requires_grad_(False)
    device = torch.device("cpu")
    return Obj(
        model=loan._Loan(host, device), processor=None, device=device, parameters=1
    )


def test_shared_tensors():
    owner = encoder()
    host = owner.model.host
    p = host.x
    old = host.bias
    with pdf.staging(owner) as (active, stats):
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(active.model, x=2, use_cache=False)
            with pytest.raises(RuntimeError):
                task.result()
        with pytest.raises(RuntimeError):
            active.model(x=4, use_cache=True)
        for x in (0, -1, 1, 3):
            assert active.model(x=x, use_cache=False).item() == 4 * x + 1
            assert host.x is p and host.bias is old and host.rope_deltas is None
    assert stats["bytes"] == 8 and stats["calls"] == 4
    assert active.model.state is None
    with pytest.raises(RuntimeError):
        active.model(x=1, use_cache=False)
    with pytest.raises(ValueError):
        with pdf.staging(owner) as (active, _):
            active.model(x=2, use_cache=False, error=True)
    assert (
        host.x is p
        and host.bias is old
        and active.model.state is host.rope_deltas is None
    )
    with pdf.staging(owner) as (active, _):
        assert active.model(x=3, use_cache=False) == 13
    host.train()
    with pytest.raises(RuntimeError):
        with pdf.staging(owner):
            pass


def test_explicit_skips_index(monkeypatch):
    data = document("green", "red", "blue")
    render = library.render
    seen = []

    def one(doc, n):
        seen.append(n)
        return render(doc, n)

    monkeypatch.setattr(library, "render", one)
    app = room.Workspace(
        Obj(writer=None, page=lambda x: pytest.fail("full volume opened"))
    )
    selected, cite = app._choose("where", data, {"page": 2})
    assert seen == [1] and cite["rgb"] == pages.identity(selected)
    assert cite["pdf"] == pages.sha(data) and cite["number"] == 2 and cite["count"] == 3
    assert cite["rank"] is None and selected.getpixel((10, 10))[0] > 200
    for n in (0, -2, 4, True, 1.5, "first"):
        with pytest.raises(ValueError):
            pdf.numbered(data, n)
    assert seen == [1]


class Palette:
    def __init__(self):
        self.calls = []

    def encode(self, pic, *, query=False):
        self.calls.append(query)
        p = np.zeros(pdf.embedding.WIDTH, np.float32)
        p[int(np.argmax(pic.getpixel((0, 0))))] = 1
        return p, {}


@pytest.fixture
def example(monkeypatch):
    clock = [0.0]

    @contextmanager
    def lease(m, *, serial):
        yield m, dict(serial=serial)

    monkeypatch.setattr(pdf, "staging", lease)
    monkeypatch.setattr(pdf, "monotonic", lambda: clock[0])
    camera = Obj(question=lambda value: Obj(picture=Image.new("RGB", (64, 64), value)))
    e = Palette()
    tool = pdf.OpenPDF(e)
    return clock, e, tool, camera


def test_cold_and_followup(example):
    clock, e, cache, eye = example
    a = document("green", "blue", "red", "blue")
    trace = {}
    first, rec = cache.choose(eye, a, "blue", audit=trace)
    assert (
        rec["number"] == 2
        and rec["rank"]["ties"] == 2
        and trace["order"] == [2, 4, 1, 3]
    )
    assert not rec["rank"]["reused"] and e.calls == [False] * 4 + [True]
    assert set(vars(cache.cached)) == {"digest", "frames", "until"}
    assert first.getpixel((0, 0))[2] > 200
    clock[0] += 118
    trace2 = {}
    other, r = cache.choose(eye, a, "red", audit=trace2)
    assert e.calls[-2:] == [True] * 2 and r["rank"]["reused"] and r["number"] == 3
    assert trace["page_vectors"] == trace2["page_vectors"]
    assert trace["question_vector"] != trace2["question_vector"]
    assert trace2["order"] == [3, 1, 2, 4]
    assert r["rgb"] == pages.identity(other)
    clock[0] += 120
    cache.expire()
    assert cache.cached is None
    assert not cache.choose(eye, a, "red")[1]["rank"]["reused"]
    b = document("blue", "blue", "red", "blue")
    assert not cache.choose(eye, b, "red")[1]["rank"]["reused"]
    with pytest.raises(ValueError):
        pdf.search(e, first, a, cache=cache.cached)
    with pytest.raises(ValueError):
        cache.choose(eye, b"%PDF-bad", "blue")
    assert cache.cached is None


def test_forget_and_tamper(example):
    clock, e, cache, eye = example
    data = document("red", "blue")
    user = room.Workspace(Obj(writer=None, eye=eye), uploaded=cache)
    assert user._choose("red", data, {})[1]["number"] == 1
    assert cache.cached
    table = cache.cached.frames
    cache.cached = replace(
        cache.cached, frames=replace(table, identities=table.identities[::-1])
    )
    with pytest.raises(ArithmeticError):
        user._choose("red", data, {})
    assert cache.cached is None
    user._choose("blue", data, {})
    assert cache.cached
    clock[0] += 121
    user.expunge()
    assert not cache.cached
    user._choose("red", data, {})
    user.clear()
    assert cache.cached is None
