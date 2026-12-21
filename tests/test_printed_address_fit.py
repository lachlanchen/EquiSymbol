from types import SimpleNamespace
import numpy as np
import pytest
from research.printed_address import record, fit, study as s
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import answer_region as r


def test_geometry():
    size = (93, 187)
    rng = np.random.default_rng(501)
    for _ in range(50):
        a, b = rng.integers(0, 42, 2)
        d, z = rng.integers(51, 91, 2)
        actual = np.zeros(size[::-1], bool)
        actual[b:z, a:d] = True
        hw = (16, 18)
        assert np.array_equal(
            r.occupancy(actual, hw), record.occupancy(size, hw, [a, b, d, z])
        )


def test_constant():
    rows = [dict(box=x, size=(8, 12)) for x in ([0, 0, 4, 6], [4, 6, 8, 12])]
    assert fit.constant(rows) == [0.0, 0.0, 0.5, 0.5]


def test_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(s, "W", tmp_path)
    monkeypatch.setattr(record.source, "member", lambda z, item: item)
    monkeypatch.setattr(record, "request", lambda *args: SimpleNamespace(ids=[2, 3]))
    signal = np.zeros((2, 6, r.HEADS), np.float16)
    monkeypatch.setattr(r, "scan", lambda *a, **kw: (None, signal, (3, 2)))
    row = dict(
        rgb="h", grid=[3, 2], size=[30, 21], box=[3, 2, 9, 9], ordinal=0, print="i"
    )
    obj, h, skip = record.part(SimpleNamespace(net=None), None, [row], 0, "s", "q")
    assert not skip and record.part(None, None, [row], 0, "s", "q")[2]
    k = record.name(0)
    files = {k + ".bin": obj["sha"], k + ".json": h}
    closed = dict(source="s", files=files)
    samples = record.Examples([row], closed)
    assert np.array_equal(list(samples)[0][0], signal)
    (tmp_path / (k + ".bin")).write_bytes(b"")
    with pytest.raises(ValueError):
        list(samples)
    assert c.sha(tmp_path / (k + ".bin")) != files[k + ".bin"]
