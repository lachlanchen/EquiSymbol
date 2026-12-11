"""Boundary tests for the real run's new adapters and source cursor."""
import json
import sqlite3

import torch

from radial.long_vision import ResidualProjection
from research import long_vision_data as data


def test_zero_update_preserves_the_projection_and_can_learn():
    old = torch.nn.Linear(7, 5).requires_grad_(False)
    adapter = ResidualProjection(old, rank=3)
    x = torch.randn(8, 7)
    assert torch.equal(adapter(x), old(x))
    adapter(x).square().sum().backward()
    assert adapter.up.weight.grad.abs().max() > 0
    assert old.weight.grad is None


def test_cursor_resumes_across_change_of_training_mix(tmp_path, monkeypatch):
    path = tmp_path/"rows.sqlite"
    monkeypatch.setattr(data, "RUN", tmp_path)
    monkeypatch.setattr(data, "DB", path)
    counts = {domain: 37 for domain in data.CYCLE}
    db = sqlite3.connect(path)
    db.execute("create table samples(domain,idx,payload,primary key(domain,idx))")
    for domain,n in counts.items():
        for i in range(n):
            item = {"answer":str(i),"en":f"E{i}","zh":f"中{i}"}
            db.execute("insert into samples values(?,?,?)",(domain,i,json.dumps(item)))
    db.commit()
    db.close()
    (tmp_path/"data.json").write_text(json.dumps({"counts":counts}))
    first, restarted = data.Stream(), data.Stream()
    assert [first.get(i) for i in range(63975,64033)] == [restarted.get(i) for i in range(63975,64033)]
    for start in (0,63984):
        batch=[first.get(i) for i in range(start,start+32)]
        trans=[row for row,domain in batch if domain=="translation"]
        assert len(trans)==(10 if start==0 else 13)
        assert len({r["answer"].lstrip("E中") for r in trans})==len(trans)
    first.db.close()
    restarted.db.close()
