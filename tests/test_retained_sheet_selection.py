import torch
import random
import pytest

from research.retained_sheet import study as s, record, teacher
from equisymbol.visual_dialogue import site_estimator as policy


def test_minimum_per_document():
    rows = [
        dict(
            page=i,
            index=i,
            id=i,
            document=str(i // 3),
            question=f"Q{i}",
            encoded=str(i),
            pixels=f"p{i}",
        )
        for i in range(27)
    ]
    a = s.choose(rows, n=4, check=3)
    random.Random(1200426).shuffle(rows)
    assert a == s.choose(rows, n=4, check=3)
    assert len({v["document"] for v in a}) == 7
    assert [p["role"] for p in a] == ["fit"] * 4 + ["check"] * 3
    with pytest.raises(ValueError):
        s.choose(rows, transfer=rows[-1:], n=4, check=3)
    with pytest.raises(ValueError):
        s.choose(rows + rows[:1], n=4, check=2)


def test_lossless_activation(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    a = torch.randn((20, policy.DEPTH), dtype=torch.bfloat16)
    b = torch.rand(21, 2).softmax(0)
    rec = record.store(0, teacher.Reading((5, 4), a, b, dict(), None))
    path = record.address(0)
    x, y = record.features(path, rec["sha256"], rec["grid"])
    assert torch.equal(a, x) and torch.equal(b, y)
    with pytest.raises(ValueError):
        record.address(1536)
    with pytest.raises(ValueError):
        record.features(path, "a" * 64, (5, 4))
    with pytest.raises(ValueError):
        record.features(path, rec["sha256"], (6, 4))
    with pytest.raises(FileExistsError):
        record.store(0, teacher.Reading((5, 4), a, b, dict(), None))


def test_current_inputs():
    assert s.source()[str(s.A / "method.md")] == s.METHOD
    assert s.source()[str(s.path("proof"))] == s.PROOF
