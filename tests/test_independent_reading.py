"""Exercise the actual prompt boundary, visual memory and branch lifetime."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol import on_page
from equisymbol.visual_dialogue import (
    ink,
    layout,
    live_layer,
    lookback,
    page_path,
    reading,
    session,
)


@pytest.fixture(scope="module")
def fixture():
    if not Path(".local/multimodal/base/tokenizer.json").is_file():
        pytest.skip("Local test uses pinned processor")
    from test_follow_ink_learning import tiny
    from research.printed_questions.prepare import processor

    torch.manual_seed(7539)
    trunk = tiny()
    bare = session.Model(processor(), trunk, None)
    bare.about = dict(model="test", edition="public", parameters=0, components={})
    trained = page_path.Model(
        bare,
        lookback.Update(trunk).eval().requires_grad_(False),
        label="write",
        pin="fixture",
    )
    pic = Image.linear_gradient("L").resize((160, 96)).convert("RGB")
    page = reading.take(layout.Page.take(pic, ()))

    def bind(model):
        return SimpleNamespace(
            model=model, camera=None, ingest=lambda v, *, page=False: reading.take(v)
        )

    return page, bind(bare), bind(trained), bind(live_layer.Reader(trained))


@pytest.mark.parametrize("index", [2, 3])
def test_both_boundaries(fixture, index):
    paper, reader = fixture[0], fixture[index]
    targets = ["Which mark?", paper]
    with on_page.opened(reader, paper) as complete:
        assert complete.prefix_length == 0
        control = [complete.read(v, limit=3) for v in targets]
        assert complete._line.history is None
    with pytest.raises(ValueError, match="Closed"):
        complete.read("After closing", limit=1)
    with on_page.opened(reader, paper, split=True) as branches:
        n = branches.prefix_length
        assert n > 1
        for j in [1, 0, 0, 1]:
            res = branches.read(targets[j], limit=3)
            expected = control[j]
            assert (
                res.turn.result.answer.record() == expected.turn.result.answer.record()
            )
            assert (
                res.trail.rgb == expected.trail.rgb == ink.visual_hash(paper.picture())
            )
            np.testing.assert_allclose(
                res.trail.weights, expected.trail.weights, atol=2e-5
            )
            assert branches._line.history is None and branches._line.trail is None
            assert branches.prefix_length == n


def test_abort(fixture):
    paper, bare, reader, _ = fixture
    with pytest.raises(ValueError, match="trained"):
        with on_page.opened(bare, paper, split=True):
            pytest.fail()
    with on_page.opened(reader, paper, split=True) as branches:

        def stop(i, paint):
            with pytest.raises(RuntimeError):
                branches.read("A nested question", limit=1)
            raise LookupError(i)

        with pytest.raises(LookupError):
            branches.read("Which?", limit=3, before_feedback=stop)
        assert branches._line.history is None
        answer = branches.read("Next", limit=2)
        assert answer.trail is not None
        head = branches._line.head
        branches._line.head = page_path.Past(head.content, head.keys, None, ())
        with pytest.raises(ArithmeticError, match="prefix"):
            branches.read("Check", limit=1)
