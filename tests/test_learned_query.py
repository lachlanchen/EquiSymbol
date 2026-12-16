from types import SimpleNamespace
import hashlib

import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch

from equisymbol import learned_query as q
from equisymbol.context_reader import ContextReader
from equisymbol.visual_runs import expected
from radial.stream_folio import Folio, Glyph
from radial.stream_image_pointer import marginal
from research.asking_with_ink import train


@pytest.mark.parametrize("m", [1, 31, 32, 65, 255, 256])
def test_alignment(m):
    raw = expected(np.array([-1], dtype="i4"), np.zeros((1, m)))
    entry = q.geometry(m)
    assert q.width(m) == (m // 32 + 1) * 32
    assert np.array_equal(raw, entry[: m + 1])
    assert not np.any(entry[m + 1 :])
    assert not np.any(entry[:, 8:])
    for n in (0, 257):
        with pytest.raises(ValueError):
            q.geometry(n)


def tiny():
    return train.Corpus(
        np.array([2, 0, 1, 2, 0, 1, 0], dtype="i4"),
        np.array([[0, 3, 2, 0, 1], [3, 4, 4, 1, 2]], dtype="i4"),
        np.array([[0, 1], [1, 1], [3, 3]], dtype="i4"),
    )


def test_no_boundary_data():
    c = tiny()
    train.check(c, 3)
    model = SimpleNamespace(device="cpu")
    projected = torch.randn(3, 128)
    b = train.Bank(c, model, projected, None)
    (raw, layout, sizes), target = b.batch(*b.offsets[0])
    assert torch.equal(raw[0, :3], projected[[2, 0, 1]])
    assert torch.equal(raw[1, :4], projected[[2, 0, 1, 0]])
    assert sizes.tolist() == [3, 4]
    assert target.tolist() == [[97, -1], [192, 384]]
    c.rows[:, 2] = c.rows[:, 1]
    e = train.Bank(c, model, projected, None)
    (same, marks, _), _ = e.batch(*e.offsets[0])
    assert torch.equal(same, raw) and torch.equal(marks, layout)
    for a, v in ((0, [1, 2]), (2, [2, 2]), (1, [3, 3])):
        z = tiny()
        z.valid[a] = v
        with pytest.raises(AssertionError):
            train.check(z, 3)


def test_query_gradient_and_all_answers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(175)
        net = ContextReader().eval().requires_grad_(False)
        model = SimpleNamespace(layer=net, device="cpu")
        b = train.Bank(tiny(), model, torch.randn(3, 128), None)
        data, target = b.batch(*b.offsets[0])
        prompt = torch.nn.Parameter(torch.zeros(q.D))
        scores = q.score(net, prompt, *data)
        for row, n in enumerate((3, 4)):
            for i in range(n):
                for j in range(i, n):
                    assert scores[row, q.index(i, j)].isfinite()
            assert scores[row].isfinite().sum() == n * (n + 1) // 2
        values = marginal(scores, target)
        exact = -torch.log(scores.softmax(-1)[1, target[1]].sum())
        torch.testing.assert_close(values[1], exact)
        g = torch.autograd.grad(values.mean(), prompt)[0]
        assert g.isfinite().all() and g.norm() > 0 and g.shape == (128,)
        # Directional check on both the single address and the two-address sum.
        with torch.no_grad():
            u = g / g.norm()

            def test_loss(v):
                return marginal(q.score(net, v, *data), target).mean()

            slope = (test_loss(prompt + 0.002 * u) - test_loss(prompt - 0.002 * u)) / 0.004
            torch.testing.assert_close(slope, g.norm(), atol=0.003, rtol=0.05)
        optim = torch.optim.AdamW([prompt], lr=0.001, weight_decay=0.0)
        v = train.step(net, data, prompt, optim, 0.001, target)
        assert v.isfinite().all() and prompt.abs().max() > 0
        assert all(p.grad is None for p in net.parameters())


def test_first_tie_and_exact_interval():
    x = torch.full((2, q.INTERVAL * 16), -torch.inf)
    x[0, q.index(0, 2)] = x[0, q.index(1, 2)] = 1.0
    x[1, q.index(2, 2)] = 2.0
    a, b = q.addresses(x)
    assert a.tolist() == [0, 2] and b.tolist() == [3, 3]


def test_new_ink_and_model_binding(monkeypatch, tmp_path):
    device = torch.device("cpu")
    layer = SimpleNamespace(training=False, encoder=SimpleNamespace(optical=lambda x: x[:, :128]))
    reader = SimpleNamespace(layer=layer, device=device, fit="ab" * 32, eye=None)
    path = tmp_path / "query.safetensors"
    save_file(dict(reader=torch.full((32,), 171, dtype=torch.uint8), prompt=torch.zeros(128)), str(path))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    obj = q.Query.load(reader, path, pin)
    with pytest.raises(ValueError):
        q.Query.load(reader, path, "00" * 32)
    reader.fit = "cd" * 32
    with pytest.raises(ValueError):
        q.Query.load(reader, path, pin)
    reader.fit = "ab" * 32

    def stub(layer, prompt, strip, features, sizes):
        raw = torch.full((1, 32 * q.INTERVAL), -torch.inf)
        raw[0, q.index(1, 1)] = 1.0
        return raw

    monkeypatch.setattr(q, "score", stub)
    monkeypatch.setattr(q, "optical", lambda eye, cells: torch.zeros(len(cells), 384))
    folio = Folio(tuple(Glyph.from_image(Image.new("RGB", (9, 17), c)) for c in ["red", "green"]))
    log = []
    visit = obj.visit(folio, lambda title: log.append(title))
    assert visit.entry is None and visit.reference.title == Folio((folio.cells[1],))
    assert log == [visit.reference.title]
    assert visit.reference.probability == 1.0 and visit.reference.second == 0.0


def test_independent_development_scoring():
    from research.asking_with_ink.transfer import joined

    c = tiny()
    ans = dict(query=np.array([[0, 2], [3, 4]], dtype="i4"), zero=np.array([[0, 1], [0, 1]], dtype="i4"))
    r, ok = joined(c, ans)
    assert r["single"]["n"] == 1 and r["long"]["n"] == 1
    assert r["all"]["gains"] == 2 and ok
    ans["query"][1, 1] = 5
    with pytest.raises(AssertionError):
        joined(c, ans)


def test_training_order_covers_edges_and_one_epoch():
    n = np.tile(np.arange(1, 257, dtype="i4"), 9)
    batches, order, a = train.schedule(n, train.SEED)
    assert sorted(order) == list(range(len(n)))
    for h, start, end in batches:
        assert end > start and end <= start + 256
        assert all(q.width(k) == h for k in n[order[start:end]])
    assert train.schedule(n, train.SEED)[2] == a
    assert train.schedule(n, train.SEED + 1)[2]["addresses"] != a["addresses"]


def test_library_reading_counts_full_families_and_every_failure():
    from research.asking_with_ink.assess import summary

    rows = []
    for i in range(1024):
        flags = dict(query=i // 4 < 96, guided=i // 4 < 24, given=True, pointer=i % 2)
        rows.append(
            dict(
                uid=i,
                family=i // 4,
                language="zh" if i % 4 < 2 else "en",
                grades={k: dict(main=v, entry=v, grounded=v) for k, v in flags.items()},
            )
        )
    scores, ok = summary(rows)
    assert ok and scores["all"]["query_minus"]["guided"]["gain"] == 288
    for lang in ("zh", "en"):
        r = scores[lang]
        assert r["outcomes"]["query"]["families_all"] == 96
        assert r["outcomes"]["pointer"]["families_any"] == 256
        assert r["outcomes"]["pointer"]["families_all"] == 0
        assert r["query_minus"]["given"]["loss"] == 320
        assert r["query_minus"]["guided"]["ci"][0] > 0
    with pytest.raises(ValueError):
        summary(rows[1:])
    for r in rows:
        if r["language"] == "en":
            r["grades"]["guided"] = r["grades"]["query"]
    assert not summary(rows)[1]
