"""Only synthetic pages in these checks. No released weights required."""

from collections import Counter
import io
from types import SimpleNamespace

import numpy as np
import torch
from equisymbol.open_reading import observations as local
from equisymbol.phrase_reader import Field
from equisymbol.phrase_runs import Lexicon, WIDTH
from research.open_reading import reader, course as k


def test_contrast_and_unique_unknown():
    x = np.zeros((32, 32), np.uint8)
    x[:, 8:] = 255
    a = local.local_ink(x)
    assert a.shape == (384,) and a.dtype == np.float32 and min(a) == 0 and max(a) == 1
    assert a[256:320].sum() > 0 and a[320:].sum() > 0
    assert np.all(k.layout(np.asarray([0, 2, 3, 0, 2, 3]), 3)[[0, 3], 8:] == 0)
    assert np.all(k.layout(np.asarray([0, 2, 3, 0, 2, 3]), 3)[[1, 4], 8] == 255)


def test_sizes_and_matching(monkeypatch):
    def teach(lang, stats):
        yield (
            "p",
            "yz z",
            [dict(q="xy", locs=[(0, 1)]), dict(q="x", locs=[(1, 2), (3, 4)])],
        )
        yield "u", "z", [dict(q="y", locs=[(0, 1)])]

    monkeypatch.setattr(k.d, "lesson", teach)
    monkeypatch.setattr(k, "tiles", lambda g: np.zeros((5, 32, 32), np.uint8))
    grid = SimpleNamespace(keys=list(range(5)), codes={" ": 1, "y": 2, "z": 3})
    lex = Lexicon(
        [[], [], [], [], [1], [2], [3], [2, 3]],
        [0.0, 0.0, 0.0, -100.0, -2.0, -2.0, -2.0, -2.0],
    )
    tables = {name: io.BytesIO() for name in k.FILES}
    assert k.project(grid, lex, tables)["questions"] == 6

    def read(name, dtype):
        return np.frombuffer(tables[name].getvalue(), dtype)

    rows = read("entries", k.INDEX)
    mates = read("mates", "u4").reshape(-1, 2)
    assert mates.tolist() == [[0, 1], [3, 4]]
    assert read("gold", "i4").tolist() == [0, 96, 288, 0] * 2
    mapped, sequence = reader.schedules(rows, mates, read("length", "u2"))
    plan = sequence[0]
    assert Counter(mapped) == Counter({0: 1, 1: 1, 2: 1, 3: 3, 4: 3, 5: 3})
    assert sum(p.pairs for p in plan) == 4
    assert len(sequence) == 4
    sizes = torch.tensor(rows.view("u4").reshape(-1, 6)[:, 2:4].astype(np.int64))
    ids = torch.tensor(read("runs", "i2").reshape(6, WIDTH)[:, :12], dtype=torch.long)
    owners = torch.zeros(6, 6, dtype=torch.long)
    a = 0
    for i, size in enumerate(sizes.sum(-1).tolist()):
        owners[i, :size] = torch.tensor(read("owners", "i2")[a : a + size])
        a += size
    with torch.inference_mode():
        net = reader.deep(8).eval()
        logits = net(
            Field(ids, owners, torch.zeros(6, 6, 384), torch.zeros(6, 6, 18), sizes)
        )
    assert logits.shape == (6, 576)
    assert (logits.argmax(-1) // 96 >= sizes[:, 0]).all()


def test_tokenizer_blob():
    from pathlib import Path
    import pytest

    if not (Path.home() / ".cache/huggingface/hub").exists():
        pytest.skip("No optional upstream model cache")
    try:
        processor = k.processor()
    except (ImportError, StopIteration):
        pytest.skip("Tokenizer unavailable")
    assert processor.id_to_piece(5) == "▁" and processor.unk_id() == 0
