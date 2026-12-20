from collections import defaultdict
from types import SimpleNamespace
import pytest
import torch
from safetensors.torch import save_file
from research.visual_localization import collect as c


def test_training_address_alignment_and_bit_flip(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "C", 7)
    monkeypatch.setattr(c, "N", 8)
    qs = [
        dict(question="One?", targets=[[0, 1]]),
        dict(question="Two?", targets=[[0, 1]]),
    ]
    rows = [
        dict(index=i, queries=qs, boxes=[None] * n) for i, n in enumerate((2, 5, 1))
    ]
    assert c.nominated([rows]) == rows
    x = c.allocate(rows)
    offsets = defaultdict(int)
    for r in rows:
        i = r["index"]
        n = len(r["boxes"])
        seq = torch.arange(4 * n * 7).reshape(4, n, 7).byte()
        words = torch.full((n, 8), i, dtype=torch.uint8)
        summary = (torch.arange(4)[:, None] + i * 10).expand(-1, 8).byte()
        c.pack_page(x, offsets, words, c.t.Answers(seq, summary))
        for j in (0, 1):
            for k in range(2):
                a = offsets["attention"] - (2 - j) * n
                assert torch.equal(x["attention"][a : a + n, k], seq[2 * j + k])
                assert torch.equal(x["summary"][2 * i + j, k], summary[2 * j + k])
        assert torch.equal(x["words"][offsets["words"] - n : offsets["words"]], words)
    f = tmp_path / "test.safetensors"
    save_file(x, f)
    c.verify_table(f, x)
    x["words"][-1, -1] += 1
    with pytest.raises(ValueError):
        c.verify_table(f, x)


def test_query_groups_no_hidden_rows():
    train = [
        dict(queries=[dict(targets=[[0, 1]]), dict(targets=[])], index=i)
        for i in range(103)
    ]
    train.append(dict(queries=[dict(targets=[])]))
    g = c.sources.groups(train)
    assert len(g) == c.sources.PARTS
    assert [r["index"] for b in g for r in b] == list(range(103))
    assert all(len(r["queries"]) == 1 for b in g for r in b)
    assert len(train[0]["queries"]) == 2


def test_detect_cache_mutation_and_assert_caps():
    kv = SimpleNamespace(keys=torch.zeros(1), values=torch.ones(1))
    page = SimpleNamespace(cache=SimpleNamespace(layers=[kv]))
    original = c.signature(page)
    c.unchanged(page, original)
    kv.values.zero_()
    with pytest.raises(RuntimeError):
        c.unchanged(page, original)
    bounds = dict(allocated=19 << 30, cgroup_peak=20 << 30, swap=0, wall_seconds=5400)
    c.ensure(bounds)
    for k, v in bounds.items():
        with pytest.raises(RuntimeError):
            c.ensure(bounds | {k: v + 1})
