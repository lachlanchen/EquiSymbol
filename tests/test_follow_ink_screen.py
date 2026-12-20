from pathlib import Path
import pytest
import torch
from test_follow_ink_learning import tiny
from equisymbol import reading
from equisymbol.visual_dialogue import session, lookback, page_path, print_page, prompt
from research.follow_ink import screen


def test_all_browser_actions(tmp_path, monkeypatch):
    from research.printed_questions.prepare import processor

    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("Requires public tokenizer")
    torch.manual_seed(567)
    trunk = tiny()
    base = session.Model(processor(), trunk, None)
    base.about = dict(
        edition="public",
        source="fixture",
        device="cpu",
        model="fixture",
        parameters=0,
        components={},
    )
    camera = print_page.Camera()
    study = page_path.Model(
        base,
        lookback.Update(trunk).eval().requires_grad_(False),
        label="follow",
        pin="fixture",
    )
    # Guarantee one known mark followed by a stop only in the random test.
    project = session.network.projector
    hits = []

    def two(m, h):
        scores = project(m, h)
        scores[0, prompt.END if len(hits) % 2 else 23] = 5000
        hits.append(1)
        return scores

    monkeypatch.setattr(session.network, "projector", two)

    def test(model):
        return reading.Reader(model, camera=camera)

    table = screen.exercise(test(study), test(base), tmp_path)
    assert len(table) == 11 and all(all(r["checks"].values()) for r in table.values())
    assert len(hits) == 48
