"""Exercise the model surface without inspecting benchmark outputs."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from equisymbol import visual_system as m


def configuration():
    return m.Configuration("joint", "ordinary", "recall", "folded", True)


def test_composition_budget():
    cfg = configuration()
    assert sum(cfg.inventory().values()) == 21_256_994 + 9472
    assert sum(replace(cfg, drawing="canvas").inventory().values()) == 21_256_994
    assert sum(replace(cfg, drawing="shared", pen="guided").inventory().values()) == 21_156_826
    assert sum(replace(cfg, drawing="shared", pen="context").inventory().values()) == 21_222_362
    assert (
        sum(m.Configuration("local", "original", "shared", "guided", False).inventory().values())
        == 20_732_233
    )
    for bad in [dict(pen="shape"), dict(reuse=1), dict(scanner="local"), dict(drawing="other")]:
        with pytest.raises(ValueError):
            replace(cfg, **bad)


def test_serialization_independent_signature():
    a = torch.tensor([0.0, 1.0])
    b = torch.tensor(3)
    expected = m.signature({"tensor": a, "n": b})
    assert expected == m.signature({"n": b, "tensor": a.clone()})
    for t in [a.long(), a[None], a.flip(0), torch.tensor([-0.0, 1.0])]:
        assert expected != m.signature({"tensor": t, "n": b})
    with pytest.raises(ValueError):
        m.signature({})


def test_definition_of_the_shared_trunk():
    state = {
        name: torch.tensor(1)
        for name in (
            "reader.names.a",
            "reader.canvas.a",
            "reader.encoder.b",
            "reader.late.w",
            "reader.gains",
            "reader.length",
            "pen.proj",
            "joint.location",
        )
    }
    groups = m.blocks(state)
    assert groups["shared"] == m.signature({"names.a": torch.tensor(1), "encoder.b": torch.tensor(1)})
    for role, tensor in [
        ("pen", "pen.proj"),
        ("spans", "reader.late.w"),
        ("drawing", "reader.gains"),
        ("joint", "joint.location"),
        ("shared", "reader.names.a"),
    ]:
        other = m.blocks({**state, tensor: torch.tensor(2)})
        assert [k for k in other if groups[k] != other[k]] == [role]
    with pytest.raises(ValueError):
        m.blocks({"oracle.answer": torch.ones(1)})


def test_strict_tensors():
    def take(t):
        return m.take(nn.Linear(2, 1, bias=False), "pen", t, "cpu")

    for x in [
        None,
        torch.ones(1, 2, dtype=torch.float64),
        torch.ones(1),
        torch.full((1, 2), float("nan")),
    ]:
        with pytest.raises(ValueError):
            take({"pen.weight": x})
    q = {"pen.weight": torch.tensor([[0.5, -0.25]])}
    a = take(q)
    assert not q and not a.training and not a.weight.requires_grad
    assert a(torch.ones(1, 2)).item() == 0.25


def test_disjoint_updates():
    from research.one_model.pack import assemble

    original = {
        k: torch.tensor(i, dtype=torch.float32)
        for i, k in enumerate(
            ("encoder.h", "canvas.x", "names.z", "late.x", "length", "ends.w", "blocks.y")
        )
    }
    drawing = {"canvas.x": torch.tensor(88.0), "gains": torch.ones(4, 2368)}
    changed = {**original, "ends.w": torch.tensor(18.0)}
    ready, root = assemble(original, changed, drawing, "recall")
    assert ready["encoder.h"] is original["encoder.h"]
    assert ready["canvas.x"] is drawing["canvas.x"]
    assert ready["ends.w"] is changed["ends.w"]
    assert root == m.signature({k: original[k] for k in ("encoder.h", "names.z")})
    with pytest.raises(ValueError):
        assemble(original, changed, {**drawing, "blocks.y": torch.zeros(1)}, "recall")
    with pytest.raises(ValueError):
        assemble(original, changed, drawing, "canvas")
    with pytest.raises(ValueError):
        assemble(original, {**changed, "encoder.h": torch.tensor(-0.0)}, drawing, "recall")
    with pytest.raises(ValueError):
        assemble(original, {**changed, "canvas.x": torch.tensor(3.0)}, drawing, "recall")


def test_duplicate_weight_rejected():
    from research.one_model.pack import signatures

    t = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        signatures({"reader": {"a": t}, "pen": {"x": t[0]}})


def test_wrong_manifest_rejected_before_loading(tmp_path):
    (tmp_path / "model.json").write_text("not a model")
    with pytest.raises(ValueError, match="Changed model"):
        m.VisualSystem.load(tmp_path, "e" * 64)


def test_one_predeclared_choice():
    from research.one_model.select import choose

    d = dict(default_camera="local", reuse=dict(local=True, joint=False))
    reading = dict(preferred="interaction")
    paint = dict(preferred="pretrain", eligible=dict(canvas=False, recall=False))
    ctx = dict(eligible=True, transfer=False, checks={"qa": True, "news": True})
    folded = dict(passes=True, improvement={"news": True, "qa": True})
    first = choose(d, reading, paint, ctx, folded)
    assert first == m.Configuration("local", "original", "shared", "guided", True)
    next_camera = dict(d, default_camera="joint")
    ctx["transfer"] = True
    eligible = dict(preferred="recall", eligible=dict(canvas=False, recall=True))
    assert choose(next_camera, reading, eligible, ctx).pen == "context"
    assert choose(next_camera, reading, eligible, ctx, folded) == m.Configuration(
        "joint", "interaction", "recall", "folded", False
    )
    with pytest.raises(ValueError):
        choose(next_camera, reading, paint, None, folded)
    with pytest.raises(ValueError):
        choose(d, reading, dict(paint, preferred="recall"), ctx)
    with pytest.raises(ValueError):
        choose(d, reading, paint, dict(ctx, eligible=False))
    with pytest.raises(ValueError):
        choose(d, reading, paint, ctx, dict(folded, passes="yes"))


def test_end_to_end_uses_images_intervals_and_stops_not_timing():
    from copy import deepcopy
    from research.one_model.verify import compare

    urls = [
        {
            "value": {
                "call": "read",
                "view": view,
                "scan": {"boxes": [[i, 1, 3, 4]]},
                "encoded": ["x", "y"],
                "result": {"left": i, "spelling": "a"},
            },
            "seconds": 0.012,
        }
        for view in ("glyph", "clean", "jpeg")
        for i in range(64)
    ] + [
        {"value": {"call": kind, "stop": "complete", "pixels": "p"}}
        for kind in ("draw", "write")
        for _ in range(16)
    ]
    second = deepcopy(urls)
    second[0]["seconds"] = 100
    assert compare(urls, second)["passed"]
    second[0]["value"]["scan"]["boxes"][0][0] += 1
    second[65]["value"]["result"]["left"] += 1
    second[66]["value"]["result"]["spelling"] = "b"
    second[129]["value"]["encoded"][1] = "z"
    second[-17]["value"]["pixels"] = "f"
    second[-1]["value"]["stop"] = "limit"
    out = compare(urls, second)
    assert not out["passed"]
    assert out["equal"] == {"read-clean": 62, "read-jpeg": 63, "read-glyph": 63, "draw": 15, "write": 15}
    with pytest.raises(ValueError):
        compare(urls, second[:-1])
    with pytest.raises(AssertionError):
        compare(urls[:-1], second[:-1])
