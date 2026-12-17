"""Source-only enrollment invariants and interface checks."""

import pytest
import torch

from . import reserve as r, requests as q, exposure, train


def test_event_kernel_value_and_gradient():
    got = train.numerical("cpu")
    assert 0 < got["values"] < 1e-11 and got["gradients"] < 1e-11


def test_new_language_instruction():
    item = dict(key="de-writing", id="a", passage="Sie läuft.", questions=["Wer?", "Was?"])
    mapped = q.prompt(item)
    assert mapped == dict(item, key="en-writing") and item["key"] == "de-writing"
    assert q.prep.turn(mapped, 0, "image")[0]["content"][1]["text"] == q.prep.INSTRUCTION["en"] + "Wer?"
    for k in r.CORE:
        doc = dict(item, key=k)
        assert q.prompt(doc) == doc


def test_selection_units():
    raw = "横\n\t段\u3000落   a á"
    assert r.horizontal(raw) == "横  段 落   a á" and len(r.horizontal(raw)) == len(raw)
    assert r.uid("en-reddit", "ab") != r.uid("en-wiki", "ab")
    with pytest.raises(ValueError):
        r.script("unregistered")
    assert r.script("de-writing") == "en" and r.script("zh-writing") == "zh"


def test_reserve_surplus():
    docs = [dict(key="en-reddit", passage="x" * 100, id=i) for i in range(155)]
    eligible, counts = exposure.choose(docs, [i < 7 for i in range(len(docs))])
    assert [x["id"] for x in eligible] == list(range(7, 135))
    assert counts["en-reddit"] == dict(source=155, pretraining=7, kept=128, short=0, surplus=20)
    assert not counts["en-wiki"]["kept"]


def test_arms_restore(tmp_path):
    from .learning import Run
    from equisymbol.evidence_reader import EvidenceReader
    from research.visual_phrases.test_reader import fixture

    torch.manual_seed(329)
    net = EvidenceReader(16, 12)
    run = Run.create("deep", net)
    run.update((fixture(), torch.tensor([[0], [96]]), 1), torch.ones(2), 0.0, 1, 5)
    meta = dict(fixture=True)
    result = train.round_trip(run, meta)
    assert result["moments"] == len(list(net.parameters()))
    new = train.export(net, tmp_path / "temp.safetensors")
    assert train.save.signature(new) == train.save.signature(net)
