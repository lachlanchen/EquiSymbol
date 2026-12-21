"""Exercise the real attention stack, visual steps, training loss, and held-answer guard."""

import json

import pytest
import torch
from PIL import Image

from equisymbol.visual_dialogue import reading_field as f
from research.reading_field import preview, mark, train, study as d
from equisymbol.setup_reader import base


def test_all_paths(monkeypatch):
    if not (base.ROOT / "config.json").exists():
        pytest.skip("Requires the original public image processor")
    from transformers import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        AutoProcessor,
    )

    cfg = json.loads((base.ROOT / "config.json").read_bytes())
    cfg["tie_word_embeddings"] = False
    cfg["text_config"].update(
        dtype="float32",
        hidden_size=32,
        num_attention_heads=2,
        head_dim=16,
        num_hidden_layers=3,
        num_key_value_heads=1,
        intermediate_size=64,
        tie_word_embeddings=False,
    )
    cfg["text_config"]["rope_scaling"]["mrope_section"] = [2, 3, 3]
    cfg["vision_config"].update(
        depth=3,
        deepstack_visual_indexes=[0, 1, 2],
        num_heads=2,
        num_position_embeddings=64,
        out_hidden_size=32,
        hidden_size=32,
        intermediate_size=64,
    )
    from time import perf_counter

    monkeypatch.setattr(d, "NOW", perf_counter)
    torch.manual_seed(81)
    model = (
        Qwen3VLForConditionalGeneration(Qwen3VLConfig(**cfg))
        .eval()
        .requires_grad_(False)
    )
    proc = AutoProcessor.from_pretrained(base.ROOT, local_files_only=True)
    monkeypatch.setitem(f.HEADS, "8b", (3, 2))
    for k, n in (("OVERVIEW", 24), ("ZOOM", 40), ("WHOLE", 64), ("CAP", 3)):
        monkeypatch.setattr(f, k, n)
    x = Image.new("RGB", (130, 199), "white")
    x.paste((9, 25, 72), (16, 1, 43, 65))
    row = dict(
        id="fixed",
        question="Does the figure reach the edge?",
        size=x.size,
        encoded="fixture",
        boxes=[[20, 1, 41, 60]],
    )
    table = {k: torch.randn(f.variables(k), 6) * 0.1 for k in f.WEIGHTS}
    out = preview.check_one(model, proc, "8b", row, x, table)
    assert set(out["decisions"]) == set(f.ORDER["8b"])
    assert out["probe_blocks"] == [0, 1, 2] and out["crops"] == 4
    assert out["unchanged"] and out["first_action_maximal"]


def test_fixed_objective_and_learning(monkeypatch):
    monkeypatch.setattr(train, "EPOCHS", 8)
    monkeypatch.setattr(train, "BATCH", 8)
    rows = torch.zeros(128, 2, 4, 3)
    rows[:, 1, 2, 0] = 7.0
    truth = torch.zeros(128, 4)
    truth[:, 2] = 1
    valid = torch.ones_like(truth, dtype=torch.bool)
    banks = torch.from_numpy(train.topology((2, 2), 4))[None].expand(len(rows), -1, -1)
    norm = train.norm(rows, valid)["change"]
    out, history = train.learn("field", (rows, valid, banks, truth), norm)
    assert history["path"][-1] < history["path"][0] and history["updates"] == 128
    assert out[0, 0] > 0 and history["top_on_training_phrase"] == 128


def test_threshold_and_cap():
    def judge(y, stop="stop"):
        return mark.grade(
            dict(text=y, valid=stop == "stop", stop=stop), ["Ab  cd", "xy"]
        )

    assert judge("ab CD ")["exact"] and not judge("ab CD ")["literal"]
    assert judge("ab ce")["anls"] == pytest.approx(0.8)
    assert judge("xz")["anls"] == judge("xy", "cap")["anls"] == 0.0
    assert not judge("", "stop")["exact"]


def test_guard_rejects_one_incomplete_size(monkeypatch):
    monkeypatch.setattr(d, "read", lambda *args: {"stage": "verified"})
    with pytest.raises((KeyError, ValueError)):
        mark.checked({"2b": "missing", "8b": "missing"})


def test_cluster_denominator_and_loss(monkeypatch):
    monkeypatch.setattr(mark, "DRAWS", 800)
    cases = []
    for i in range(8):
        scores = {}
        for scale, arms in f.ORDER.items():
            for arm in arms:
                correct = (arm == "field") == (i != 0)
                scores[scale + "-" + arm] = mark.grade(
                    dict(text="y" if correct else "n", valid=True, stop="stop"), ["y"]
                )
        cases.append(dict(picture="a" if i == 0 else "b", scores=scores))
    report = mark.summarize(cases)
    assert report["images"] == 2 and not report["offer"]
    assert report["field_minus"]["8b"]["centre"]["anls"] == dict(
        change=0.75, bounds=[-1, 1], gain=7, loss=1, ties=0
    )
