import numpy as np
import pytest
import torch
from radial.stream_codec import START, USER, V, ASSISTANT, END
from radial.stream_interleaved import Adapter
from radial.stream_language import StreamLM, LanguageConfig
from research.stream_mixed_material import INDEX
from research.train_stream_interleaved import Cases, rate, UPDATES


def test_rate():
    assert rate(256) == 0.0006 and rate(1) == 0.0006 / 256
    assert rate(UPDATES) == pytest.approx(0.00006)
    with pytest.raises(ValueError):
        rate(UPDATES + 1)


def test_emission_boundaries():
    toy = object.__new__(Cases)
    toy.idx = np.array(
        [(0, 2, 3, 2, 1, 0, 7, 3, 0, 7, 2), (2, 1, 1, 1, 0, 10, 5, 2, 9, 5, 3)], dtype=INDEX
    )
    toy.bank = np.array([0, 2, 3], dtype=np.uint32)
    toy.ids = dict(
        v=np.array(
            [
                START,
                USER,
                V + 1,
                V,
                V + 1,
                END,
                ASSISTANT,
                V,
                18,
                END,
                START,
                USER,
                V,
                END,
                ASSISTANT,
                V,
                END,
            ],
            np.uint16,
        ),
        h=np.array(
            [START, USER, 3, 8, 3, END, ASSISTANT, 8, END, START, USER, 42, END, ASSISTANT, 23, 16, END],
            np.uint16,
        ),
    )
    g = (
        StreamLM(LanguageConfig(width=12, heads=3, kv=1, depth=3, hidden=64))
        .requires_grad_(False)
        .eval()
    )
    for handles in (False, True):
        a = Adapter(g.cfg, 0 if handles else 9)
        features = None if handles else torch.randn(4, 9)
        b = toy.batch(np.array([1, 0]), features, "cpu")
        if not handles:
            assert b.occ.index.tolist() == [[2, 0, 0], [2, 3, 4]]
            assert b.occ.objects.tolist() == [[0, 0, 0], [1, 0, 1]]
            assert b.slot.tolist() == [4, 5, 6, 7, 8]
            assert b.target.tolist() == [V, END, V, 18, END]
            assert torch.equal(b.occ.features[0, 0], features[3])
        else:
            assert b.occ is None
            assert b.target.tolist() == [23, 16, END, 8, END]
        both = b.measure(g, g.dic(), a)
        singles = torch.cat(
            [toy.batch(np.array([i]), features, "cpu").measure(g, g.dic(), a) for i in (1, 0)]
        )
        torch.testing.assert_close(both, singles, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b.parts(both)[1:3], both.detach())
        both.mean().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in a.parameters())
