from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from equisymbol.visual_dialogue import sibling, network, session
from research.linked_pages import individual as run, individual_score as grade
from test_visual_trace import tiny


def test_gate():
    meta = dict(weights=dict(predict="a", regular="b", fork="f"))
    results = {
        k + "/pair": dict(
            primary={
                "fork-regular": dict(lower=0),
                "regular-predict": dict(lower=0.05),
                "fork-predict": dict(lower=0.025),
            }
        )
        for k in run.sources.HOLD
    }
    g = dict(
        freeze="h",
        weights=meta["weights"],
        results=results,
        decision=dict(
            primary=dict(regular=True, fork=True),
            additional_prediction=False,
            scope_limited="regular",
        ),
    )
    assert run.qualify(meta, g, "h") == "regular"
    g["decision"]["scope_limited"] = "fork"
    with pytest.raises(ValueError):
        run.qualify(meta, g, "h")
    results["test/pair"]["primary"]["regular-predict"]["lower"] = 0
    g["decision"]["primary"]["regular"] = False
    assert run.qualify(meta, g, "h") == "fork"
    with pytest.raises(ValueError):
        run.qualify(meta, g, "other")


def test_full_pair_denominator():
    cases = []
    labels = {}
    raw = {"predict": {}, "fork": {}}
    for split in run.sources.HOLD:
        for i in range(50):
            a, b = f"{split}_{i}_left", f"{split}_{i}_right"
            labels[a] = ["62"] if i != 0 else []
            labels[b] = ["17"]
            for lang in ("en", "zh"):
                j = len(cases)
                cases.append(
                    dict(
                        task=split,
                        section="pair",
                        cluster=i,
                        language=lang,
                        index=j,
                        pages=[dict(id=a), dict(id=b)],
                    )
                )
                for x, v in grade.m.DIRECTIONS:
                    for arm in raw:
                        val = "62\n17" if arm == "predict" or x == v else "17\n62"
                        raw[arm][f"{j}/{x}{v}"] = dict(
                            text=val,
                            valid=True,
                            stop="close",
                            feedback=[0, 1],
                            visible=val,
                            size=5,
                        )
    report, items = grade.grades(cases, raw, labels, "fork")
    assert len(items) == 200
    for split in run.sources.HOLD:
        r = report[split]
        assert r["arms"]["fork"]["all_eight"] == 49
        assert r["arms"]["fork"]["complete_groups"] == 98
        assert r["arms"]["predict"]["complete_groups"] == 0
        assert r["paired"]["n"] == 50 and r["paired"]["lower"] > 0
    with pytest.raises(ValueError):
        grade.grades(cases[:-1], raw, labels, "fork")


def test_runtime(tmp_path, monkeypatch):
    trunk = tiny()
    # Same q, v, o, down update family on a small real transformer.
    create = network.Update
    monkeypatch.setattr(network, "Update", lambda trunk: create(trunk, blocks=3))
    parent = session.Model(None, trunk, None)
    parent.about = {
        "base": "u",
        "components": {"backbone": sum(p.numel() for p in trunk.parameters())},
    }

    def prepare(arm, device):
        assert (arm, device) == ("untouched", "cpu")
        return parent

    monkeypatch.setattr(sibling.runtime, "load", prepare)
    state = network.Update(trunk).state_dict()
    for z in state.values():
        z.normal_(std=0.01)
    path = tmp_path / "test.safetensors"
    save_file(state, path)
    weight = run.c.sha(path)
    model = sibling.load("alternate", path, expected=weight, base="u", device="cpu")
    assert model.trunk is parent.trunk and model.delta and parent.delta is None
    assert model.about["components"]["adapter"] == sum(
        z.numel() for z in state.values()
    )
    assert all(torch.equal(v, state[k]) for k, v in model.delta.state_dict().items())
    assert model.about["adapter"] == weight
    with pytest.raises(ValueError):
        sibling.load("alternate", path, expected=weight, base="s", device="cpu")
    with pytest.raises(ValueError):
        sibling.load("alternate", path, expected="x", base="u", device="cpu")


def test_ink_and_positions():
    row = dict(n=125, message=dict(ink="abc", planes=[dict(n=30), dict(n=45)]))
    value = SimpleNamespace(
        question=SimpleNamespace(glyphs=SimpleNamespace(fingerprint="abc")),
        result=SimpleNamespace(prompt_positions=125, reused=0),
    )
    view = dict(route="inline", positions=125, pictures=[30, 45])
    run.check(row, value, view)
    for field in (dict(pictures=[45, 30]), dict(route="compact"), dict(positions=124)):
        with pytest.raises(ValueError):
            run.check(row, value, view | field)
    assert all(not Path(k).is_absolute() for k in run.CODE)
