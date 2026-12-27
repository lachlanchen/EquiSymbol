import numpy as np
import torch
import pytest
from PIL import Image, ImageDraw
from research.reading_on import course as k, preflight
from equisymbol.reading_on import canvas as cv, model as m
from equisymbol.ink_span import answer as a


def test_physical_pack():
    gen = np.random.default_rng(127)
    rows = []
    cells = []
    cases = []
    for i in range(32):
        q = gen.integers(1, 37, (int(gen.integers(1, 126)),))
        p = gen.integers(
            1, 37, (509 - len(q) if i == 0 else int(gen.integers(1, 323)),)
        )
        y = gen.integers(1, 37, (96 if i == 0 else int(gen.integers(1, 97)),))
        rows.append([len(cells), len(p), len(q), len(y), i % 3, i])
        cases.append((p, q, y))
        cells.extend([*q, *p, *y])
    rows = np.asarray(rows, np.int32)
    x, n, q, y, valid = k.pack(np.asarray(cells, np.uint16), rows)
    assert x.shape[1] == 512 and y.shape[1] == 97
    for i, (p_, q_, answer) in enumerate(cases):
        assert q[i] == len(q_)
        assert x[i, : n[i]].tolist() == [0, *q_, 0, *p_, 0]
        assert y[i, valid[i]].tolist() == [*answer, 0] and not y[i, ~valid[i]].any()
        assert not x[i, n[i] :].any()
    eye = cv.inputs([(p_, q_) for p_, q_, _ in cases], "cpu")
    assert all(
        np.array_equal(a, b.numpy()) for a, b in zip((x, n, q), eye, strict=True)
    )
    ids = k.exposures(rows, 2)
    assert np.array_equal(np.bincount(ids), np.where(rows[:, 4] == 2, 8, 1))
    for s in range(2):
        batches = k.groups(rows, ids, k.SEED + s, batch=7)
        assert max(map(len, batches)) == 7
        assert np.array_equal(np.sort(np.concatenate(batches)), ids)


def test_shared_bias(tmp_path, monkeypatch):
    v = np.array([4, 1, 2, 2, 3, 1, 4, 2, 2, 1, 4], np.uint16)
    cols = np.array([[0, 2, 1, 2, 0, 2], [5, 3, 1, 2, 1, 0]], np.int32)
    monkeypatch.setattr(k, "array", lambda r, name: v if name == "values" else cols)
    lesson = k.Lessons.get(
        dict(sources=dict(small=0, large=1), symbols=len(v), n=2, schedule=9, bank=4)
    )
    raw = np.array([9, 1, 8, 8, 1]) + 0.5
    assert np.allclose(
        (lesson.initial_bias - lesson.initial_bias[0]).exp().numpy(), raw / raw[0]
    )
    assert lesson.decisions == 27 and np.allclose(
        lesson.initial_bias.mean(), 0, atol=1e-6
    )
    init = []
    for name in ("jump", "fold", "follow"):
        net = lesson.create(name, "cpu")
        init.append(k.weight_hash(net, True))
    assert len(set(init)) == 1


def painted(n):
    x = Image.new("L", (32, 32), 255)
    ImageDraw.Draw(x).line((n, 0, n, 28), 0)
    return cv.pressure(x)


def test_unknown_and_verified_step():
    torch.manual_seed(234)
    language = a.context.Reader(3, depth=2)
    language.directions.normal_(std=0.1)
    language.marker.normal_(std=0.1)
    front = torch.nn.ModuleDict(dict(eye=a.eye.Eye(3)))
    frozen = a.Model(front, language).requires_grad_(False).eval()
    table = np.frombuffer(
        b"".join(sorted([painted(i) for i in range(1, 4)])), np.uint8
    ).reshape(3, 128)
    more = cv.features(frozen, table[2:])
    room = cv.Room.make(frozen, table, np.array([1, 1, 2]), more)
    assert torch.equal(room.basis[1], language.directions[:2].mean(0))
    assert torch.equal(room.basis[3], more[0])
    x, y, z = painted(1), painted(22), bytes(128)
    assert cv.pressure(cv.expand(y)) == y
    with pytest.raises(ValueError):
        cv.units(x + b"a")
    tests = [(x + y + z, y), (x, x + z)]
    ids, basis, out = room.extend(tests)
    assert (
        out == [y, z] and len(basis) == 6 and torch.equal(basis[-1], language.marker[0])
    )
    assert b"".join(room.tile(t, out) for t in ids[0][0]) == tests[0][0]
    net = m.Writer(len(room.basis), "follow")
    p, n, q = cv.inputs([(t[0][:1], t[0][:1]) for t in ids], "cpu")
    target = torch.tensor([[1, 0], [3, 0]])
    check = preflight.agree((p, n, q, target, target >= 0), net, room)
    assert check["decisions"] == 4 and check["normalization"] < 2e-5
    records = list(room.run(net, tests, limit=3))
    assert len(records) == 2
    for item, raw in records:
        assert raw == b"".join(room.tile(v, out) for v in item["marks"])
        assert item["length"] + 1 == len(item["trace"])


def test_source_ties_ignore_batched_intern_order():
    from equisymbol.reading_on import filter as f

    source = torch.tensor([[0, 3, 4, 0], [0, 4, 3, 0], [0, 4, 3, 0]])
    prev = torch.zeros_like(source, dtype=torch.float32)
    draw = torch.tensor([[0.1, 0.1, 0.2], [0.1, 0.1, 0.2], [0.1, 0.3, 0.0]])
    jump = torch.tensor([0.0, 0.3, 0.3, 0.0])[None, :].expand(3, -1)
    word, *_ = f.write(prev, source, draw, jump, torch.zeros(3), 5)
    assert word.tolist() == [3, 4, 1]
