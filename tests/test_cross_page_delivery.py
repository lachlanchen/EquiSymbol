"""Exercise the actual request adapters and probability recount."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from equisymbol import cross_page, cross_reader
from equisymbol.ink_span.context import Reader
from equisymbol.reading_on.canvas import Room
from research.cross_page import panels, assess, check, seal, write


def synthetic():
    torch.manual_seed(101)
    model = Reader(5, 1)
    with torch.no_grad():
        model.marker.normal_()
    tiles = np.arange(7 * 128).reshape(7, 128).astype("u1")
    tiles[:, 0] = np.arange(7)
    data = [bytes(a) for a in tiles]

    def ink(values):
        return b"".join(data[ord(x) - 97] for x in values)

    room = Room(
        SimpleNamespace(language=model),
        tiles,
        torch.randn(8, 768),
        {v: i + 1 for i, v in enumerate(data)},
    )
    model.requires_grad_(False).eval()
    return ink, room, cross_page.Judge().eval()


def test_detailed(monkeypatch):
    monkeypatch.setattr(write, "clock", write.perf_counter)
    ink, room, judge = synthetic()
    q = panels.Request(
        "library",
        5,
        "x",
        "abc",
        "ddaa",
        ["abcaaa" * 2, "abcacd" * 3, "efe" * 5, "dafabab" * 2],
        2,
    )
    result, address, scores, other = write.native(
        room, judge, q, SimpleNamespace(ink=ink)
    )
    assert result["native"]["start"] == result["single"]["start"]
    assert result["native"]["end"] == result["single"]["end"]
    assert len(scores) == len(other) == 4
    for name, blob in [("options", scores), ("swap", other)]:
        for block, p, info in zip(blob, q.pages, result[name], strict=True):
            assert len(block) == len(p) and seal.verify(block, info) < 1e-11
    for mode in ["chosen", "raw", "certain", "overlap"]:
        assert seal.decide(result["options"], mode) == address[mode]
    bunch = cross_reader.compare(
        room, judge, list(map(ink, q.pages)), ink(q.question), archive=True, batch=3
    )
    assert len(bunch.records()) == len(q.pages)
    for a, b in zip(bunch.endpoints, bunch.records(), strict=True):
        assert seal.verify(a, b) < 1e-12
    with pytest.raises(ValueError):
        cross_reader.compare(room, judge, [ink("d" * 495)], ink("a" * 33))
    with pytest.raises(ValueError):
        cross_reader.compare(room, judge, [ink("a"), b""], ink("abcd"))
    assert len(q.navigation()[0]) == 4


def test_calibration_on_equal_logits():
    for size in (2, 3, 9):
        x = 1 - 1 / size
        logits = np.log(x / (1 - x))
        coords = [{"chosen": float(logits)} for _ in range(size)]
        d = assess.certify(coords, [0] + [1] * (size - 1))
        assert d["charge"] == pytest.approx(x)
        assert d["charge"] == pytest.approx(d["squares"])
        assert d["miss"] == 1
        d = assess.certify(coords, [1] + [0] * (size - 1))
        assert not d["charge"] and not d["miss"]
    assert check.contains(b"a" * 128 + b"b" * 128, b"b" * 128)
    assert not check.contains(b"a" * 128 + b"b" * 128, b"a" * 76 + b"b" * 52)


def test_matched_samples():
    gen = np.random.default_rng(27)
    for section in ("fresh", "library"):
        groups = [
            {
                "arms": {
                    k: dict(
                        presence=1,
                        exact=gen.integers(2),
                        any=gen.integers(2),
                        f1=gen.random(),
                    )
                    for k in panels.ARMS
                },
                "panel": section,
                "accept": int(i % 4 != 0),
            }
            for i in range(64)
        ]
        stored = assess.compare(groups)
        assert max(check.intervals(stored, groups)) < 1e-13
