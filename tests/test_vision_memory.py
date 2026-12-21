import pytest
import torch
import numpy as np

from equisymbol import vision_memory as vm, on_page

pytest_plugins = ["test_independent_reading"]


@pytest.mark.parametrize("policy", ["together", "separate"])
def test_real_vision_boundaries(fixture, policy):
    page = fixture[0]
    reader = fixture[3]
    q = ["Where?", page, "Which mark?", page]
    with on_page.opened(reader, page) as baseline:
        expected = [baseline.read(v, limit=3) for v in q]
    trunk = reader.model.trunk
    before = trunk.get_image_features
    with vm.opened(reader, page, policy=policy) as view:
        assert view._line.local.model.trunk.visual is trunk.visual
        assert view._line.local.model.trunk.language_model is trunk.language_model
        for x, ref in zip(q, expected, strict=True):
            answer = view.read(x, limit=3)
            assert not answer.turn.result.reused
            assert answer.turn.result.answer.record() == ref.turn.result.answer.record()
            np.testing.assert_allclose(
                answer.trail.weights, ref.trail.weights, rtol=1.0e-5, atol=1.0e-6
            )
            assert view._line.history is None
            assert trunk.get_image_features == before
        assert view.usage()["calls"] == 4
        assert view.usage()["questions"] == 2
        assert view.usage()["hits"] == (1 if policy == "together" else 3)
        assert view.usage()["retained"] > 0
    assert not view._line.features.retained
    assert view._line.local is None
    with pytest.raises(ValueError):
        view.read("After", limit=1)


def test_tensor_not_just_shape(fixture):
    page = fixture[0]
    reader = fixture[3]
    with vm.opened(reader, page) as handle:
        plane = handle._line.source.plane
        data = plane.values.clone()
        grid = torch.tensor([plane.grid])
        cache = handle._line.features
        cache.encode(data, grid)
        data[5, 1] += 0.01
        with pytest.raises(ValueError, match="Changed"):
            cache.encode(data, grid)
        with pytest.raises(ValueError, match="Changed"):
            cache.encode(plane.values, grid[:, [0, 2, 1]])
        assert not cache.hits
        cache.encode(plane.values, grid)
        assert cache.hits == 1
    assert not cache.retained
    with pytest.raises(RuntimeError):
        cache.encode(data, grid)


def test_block_unintended_modes(fixture):
    with pytest.raises(ValueError):
        with vm.opened(fixture[3], fixture[0], policy="prefix"):
            pass
    with pytest.raises(ValueError):
        with vm.opened(fixture[2], fixture[0]):
            pass


def test_private_question_does_not_survive(fixture):
    page, reader = fixture[0], fixture[3]
    with vm.opened(reader, page, policy="separate") as handle:
        handle.read(page, limit=1)
        x, g, (top, early) = handle._line.features.cached
        for t in (x, g, *top, *early):
            assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
        assert len(g) == 1
        assert len(x) == g.prod().item()
