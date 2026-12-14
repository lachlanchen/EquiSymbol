from itertools import product
import numpy as np
import torch
import pytest

from radial import stream_print_link as link
from radial.stream_glance_cpu import Observation, layout
from research import enroll_stream_links as sources, train_stream_link as training


def test_count_physical_and_appearance():
    torch.manual_seed(8)
    net = training.Metric().eval()
    state = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    assert sum(v.size for v in state.values()) == 20608
    assert 100 * (link.PARAMETERS + 381666) <= 40566178
    f = link.Link(state)
    rng = np.random.default_rng(47)
    a = rng.random((20, 256), dtype=np.float32)
    a[0] = 0
    np.testing.assert_allclose(f.project(a), net(torch.from_numpy(a)).detach(), atol=1e-6)
    with pytest.raises(ValueError):
        link.Link({**state, "class_table": a})
    with pytest.raises(ValueError):
        f.infer(a, np.array([0, 1, 23]), 1)
    with pytest.raises(ValueError):
        f.infer(a + 1, np.array([0, 1, 9]), 1)


def test_edges_only():
    # The two rows on the right have the same measured areas in different frames.
    rng = np.random.default_rng(51)
    p = rng.random((2, 256), dtype=np.float32)
    p[p < 0.7] = 0
    ink = np.vstack((p, p, np.zeros((2, 256), dtype=np.float32)))
    ids = np.array([0, 1, 0, 4, 2, 3, 2, 5], np.int32)
    obs = Observation(ink, ids, 4, layout(ids, 4))
    net = training.Metric()
    f = link.Link({k: v.detach().numpy() for k, v in net.state_dict().items()})
    out, links = f.apply(obs, raw=True)
    assert links == {0: 2, 1: 3}
    assert link.shifted(links) == {0: 3, 1: 2}
    assert out is not obs and out.index is ids and out.pictures is ink
    assert np.array_equal(out.margins[:, :8], obs.margins[:, :8])
    assert np.array_equal(out.margins, layout(np.array([2, 3, 2, 4, 2, 3, 2, 5]), 4))
    assert not obs.margins[:, 8:].any()
    assert f.infer(ink, np.array([2, 3, 2, 3, 5]), 2) == {}
    assert f.infer(ink, np.array([4, 5]), 1) == {}


def test_separation_and_retained_exact():
    assert link.candidates(np.array([[0.96]]), [1], [1]) == {}
    assert link.candidates(np.array([[0.99]]), [1], [2]) == {1: 2}
    assert link.candidates(np.array([[0.7], [0.69]]), [1, 2], [3]) == {}
    assert link.candidates(np.array([[0.649]]), [1], [2]) == {}
    assert link.candidates(np.array([[0.7, 0.7]]), [1], [2, 3]) == {}
    assert link.candidates(np.array([[0.99, 0.99], [0.0, 1.0]]), [1, 3], [2, 3]) == {}
    assert link.candidates(np.array([[0.97, 0.1], [0.1, 1.0]]), [1, 3], [2, 3]) == {1: 2}
    for links in ({2: 3}, {1: 2}, {2: 1}, {1: 3, 4: 3}, {3: 1}):
        with pytest.raises(ValueError):
            link.collapse(np.array([1, 2, 4, 2, 3]), 3, links)


def test_all_spans():
    rng = np.random.default_rng(15)
    for nq, np_ in product((1, 2, 3, 4, 7, 8, 14, 16, 17, 23), repeat=2):
        ids = rng.integers(0, 3, nq + np_)
        evidence = link.runs(ids, nq)
        reference = np.zeros_like(evidence)
        for k, n in enumerate((1, 2, 4, 8, 16)):
            for i, j in product(range(nq - n + 1), range(nq, nq + np_ - n + 1)):
                if np.array_equal(ids[i : i + n], ids[j : j + n]):
                    reference[[i, j], 2 * k] = 1
                    reference[[i + n - 1, j + n - 1], 2 * k + 1] = 1
        assert np.array_equal(evidence, reference)
        assert np.array_equal(evidence, layout(ids, nq)[:, 8:])


def test_no_ambiguous_conversion():
    assert sources.unambiguous(
        {"A": ["B"], "B": ["C"], "D": ["E", "F"], "G": ["H"], "I": ["J"]},
        {"B": ["A"], "C": ["B"], "E": ["D"], "H": ["G"], "J": ["I", "l"]},
    ) == {"G": "H"}
    assert list(link.shifted({7: 8}).items()) == [(7, 8)]


def test_euclidean_cosine_and_real_gradients():
    x = torch.rand((2, 17, 256))
    net = training.Metric()
    scores = net(x)
    assert torch.allclose(scores.norm(dim=-1), torch.ones(2, 17))
    a, b = training.loss(net, x)
    a.backward()
    assert 0 <= b.item() <= 1
    assert all(v.grad.isfinite().all() and v.grad.norm() > 0 for v in net.parameters())
    assert training.rate(training.COUNT) == 0.00010
