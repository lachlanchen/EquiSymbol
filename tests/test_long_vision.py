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


def test_supplement_requires_the_exact_previous_source_pins():
    from pathlib import Path
    from research.long_vision_curriculum import compatible_prior
    from research.formation_clauses import DIR
    trainer=Path("/project/research/train_long_vision.py")
    old={str(trainer):"87c63943cf87140e1a00577c83ef7f998080cd87ac49c4a11571505ab468d0a3","corpus":"original"}
    new=dict(old)
    new.update({str(trainer):"new",str(DIR/"seal.json"):"seal","research/formation_clauses.py":"renderer",
                "research/long_vision_curriculum.py":"mixture"})
    assert compatible_prior(old,new,trainer)
    assert not compatible_prior(old,dict(new,corpus="changed"),trainer)
    assert not compatible_prior(old,{k:v for k,v in new.items() if k != str(DIR/"seal.json")},trainer)


def test_reserved_formation_requires_head_and_visible_evidence():
    from research.formation_clauses import grade
    row=dict(head="休",clause="从人依木",absent=False)
    assert grade(row,"休。《说文》说「从人依木」。")["correct"]
    assert not grade(row,"图中没有《说文》释文。")["correct"]
    assert not grade(row,"从人依木。")["correct"]
    row["absent"]=True
    assert grade(row,"休。图中没有释文，无法据此回答。")["correct"]
    assert not grade(row,"休。虽然没有原文，但从人依木。")["correct"]
