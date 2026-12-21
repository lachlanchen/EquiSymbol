# ruff: noqa: F811
import functools
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from equisymbol.visual_dialogue import (
    lesson_data,
    lesson_state,
    lesson_training as tr,
    network,
)
from test_visual_lessons import single_block
from test_shared_reader import loaded  # noqa:F401


def test_plan():
    opts = tr.Settings(batch=11)
    steps = opts.plan(23)
    assert list(map(len, steps)) == [11, 11, 1] and steps == opts.plan(23)
    assert sorted(sum(steps, [])) == list(range(23))
    with pytest.raises(ValueError):
        tr.Settings(batch=True).plan(15)
    with pytest.raises(ValueError):
        tr.Settings(peak=float("inf")).plan(15)


def collection(root):
    kl = [
        dict(question="Color?", answer="Tan", page_text="Name tan", phrase=True),
        dict(question="What time?", answer="8"),
        dict(question="Who?", answer="Lin", page_text="Matt and Lin"),
    ]
    path = root / "lessons.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in kl))
    return lesson_data.Source(path)


def test_one_pass_restores_and_serves_with_same_network(loaded, tmp_path, monkeypatch):
    single_block(monkeypatch)
    monkeypatch.setattr(
        network, "Update", functools.partial(network.Update, blocks=1, rank=7)
    )
    loaded.about["revision"] = "test"
    loaded.net.eval().requires_grad_(False)
    settings = tr.Settings(batch=2)
    source = collection(tmp_path)
    reader = tmp_path / "reader"
    full = tmp_path / "full"
    reports = []
    first = tr.fit(
        loaded, source, reader, settings=settings, pause=1, progress=reports.append
    )
    assert first["status"] == "paused" and first["processed"] == 2
    assert first["weights"] is None and not (reader / "fit.json").exists()
    with pytest.raises(FileNotFoundError):
        with tr.personalized(loaded, reader):
            pass
    with pytest.raises(ValueError, match="settings changed"):
        tr.fit(loaded, source, reader, settings=tr.Settings(batch=1), resume=True)
    last = tr.fit(
        loaded, source, reader, settings=settings, resume=True, progress=reports.append
    )
    assert last["restored"] == first["checkpoint"] and last["processed"] == 1
    assert last["weights"] and [x["answers"] for x in reports] == [2, 1]
    uninterrupted = tr.fit(loaded, source, full, settings=settings)
    assert (
        uninterrupted["status"] == "complete"
        and uninterrupted["weights"] == last["weights"]
    )
    assert (full / "fit.json").read_bytes() == (reader / "fit.json").read_bytes()
    card = lesson_state.read_json(reader / "fit.json")
    assert card["config"]["count"] == 3 and card["parameters"] == last["parameters"]
    weights = lesson_state.read_tensor_file(
        full / "reader.safetensors", last["weights"]
    )
    assert any(
        torch.count_nonzero(v).item()
        for k, v in weights.items()
        if k.endswith("expand")
    )
    assert all(p.grad is None for p in loaded.net.parameters())
    with tr.personalized(loaded, reader) as app:
        assert (
            app.net is loaded.net
            and app.about["adapter_sha256"] == last["weights"]
            and not app.allowed
        )
        with ThreadPoolExecutor(1) as work:
            result = work.submit(
                app.photograph, "How?", page="Ink", limit=2, sight=True
            ).result(timeout=15)
        assert result.about["arm"] == "personal"
        with pytest.raises(ValueError, match="Cannot stack"):
            with tr.personalized(app, reader):
                pass
    assert not any(x._forward_hooks for x in loaded.net.modules())
    change = tr.fit(loaded, source, tmp_path / "new", start=Path(full))
    assert change["processed"] == 3 and change["initial"] == last["weights"]
    assert change["restored"] is None and change["weights"] != last["weights"]
