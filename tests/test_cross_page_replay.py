"""End-to-end checks of article routing, optical evidence and quarantine."""

from copy import deepcopy
import json
from zipfile import ZipFile

import pytest
import torch
from test_visual_language import system, files  # noqa:F401
from equisymbol.evidence_pair import Selector, PairIndex
from equisymbol.bundle_evidence import Bundle
from equisymbol.across_pages import AcrossPages
from equisymbol.visual_cache import identity
from research.reading_across_pages import emit, seal, paper


@pytest.mark.parametrize("printed", [True, False])
@torch.inference_mode()
def test_reconstruct(printed, system, tmp_path):  # noqa:F811
    row = dict(id="record", order=4, source="article")
    docs = [
        ("Ocean", "The Pacific has many islands."),
        ("Grass", "A tree bending in the rain."),
        ("City", "A large city is near the grass."),
    ]
    z = Bundle.prepare(system.layer, "Where is the city?", docs)
    split = [(a.title, a.body) for a in z.articles]
    register = system.layer.eye.register
    if printed:
        press = paper.Press()
        inputs = [press.article(t, b)[0] for t, b in docs]
        defs = {identity(c): i for i, c in enumerate(register)}
    else:
        inputs = defs = None
    model = PairIndex().eval().requires_grad_(False)
    s = dict(
        linked=Selector(model, "linked"),
        individual=Selector(model, "individual"),
        coverage=Selector(),
        erased=Selector(model, "linked"),
        all=None,
    )
    readers = {k: AcrossPages(system.context, system.layer, v) for k, v in s.items()}
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "x") as file:
        r = emit.one(row, z.question, split, z.pictures, readers, inputs, emit.Gallery(file), defs)
    # Verify after a real text round trip, including the floating point scores.
    r = json.loads(json.dumps(r, allow_nan=False))
    white = z.pictures.cells[z.pictures.space]
    if printed:
        groups = [seal.field(a, b, register, white) for a, b in zip(r["pages"], inputs, strict=True)]
    else:
        groups = []
        for a in z.articles:
            original = [z.pictures.cells[k] for k in a.joined(z.pictures.space)]
            groups.append((original, original, ()))
    seen = set()
    with ZipFile(archive) as file:
        for arm, record in r["answers"].items():
            assert record["issue"] is None and record["text"]
            seal.check_answer(record, arm, len(z.question), groups, file, seen)
            assert record["ns"] > 0
        assert set(file.namelist()) == seen
        witness = deepcopy(r["answers"]["linked"])
        witness["visual"] = "1" * 64
        with pytest.raises((KeyError, ValueError)):
            seal.check_answer(witness, "linked", len(z.question), groups, file, seen)
        witness = deepcopy(r["answers"]["linked"])
        witness["address"]["candidates"] += 1
        with pytest.raises(AssertionError):
            seal.check_answer(witness, "linked", len(z.question), groups, file, seen)
        witness = deepcopy(r["answers"]["erased"])
        witness["decision"]["probability"] = 0.0
        with pytest.raises(AssertionError):
            seal.check_answer(witness, "erased", len(z.question), groups, file, seen)


def test_reference_check_rejects_bad_release(monkeypatch, tmp_path):
    monkeypatch.setattr(emit, "OUT", tmp_path / "absent")
    with pytest.raises(ValueError):
        seal.verify("")
