import itertools
import math
import numpy as np
import pytest
from PIL import Image
from radial.stream_folio import Glyph, Folio
from radial.stream_clay_context import (
    K,
    Lexicon,
    Eye,
    representatives,
    kernel,
    normal,
    probabilities,
    incoming,
    exchange,
    chains,
)
from research.stream_clay_order import transitions, extract


def exhaustive(v, w, breaks):
    result = np.zeros_like(v)
    for path in itertools.product(range(v.shape[1]), repeat=len(v)):
        mass = math.prod(v[i, x] for i, x in enumerate(path)) * math.prod(
            w[u, t] for i, (u, t) in enumerate(zip(path, path[1:]), 1) if not breaks[i]
        )
        for i, k in enumerate(path):
            result[i, k] += mass
    return normal(result)


def test_actual_chain_vs_enumeration():
    rng = np.random.default_rng(4037)
    for k in (2, 3, 5):
        f = kernel(rng.integers(0, 16, (k, k)))
        for n in range(1, 6):
            eyes = normal(rng.random((n, k)))
            cuts = rng.random(n) > 0.7
            cuts[0] = True
            for w in (f**0.5, f.T):
                msg = incoming(eyes, cuts, w)
                assert np.allclose(normal(eyes * msg), exhaustive(eyes, w, cuts), atol=1e-14, rtol=0)
                for i in range(n):
                    changed = eyes.copy()
                    changed[i] = eyes[i, ::-1]
                    assert np.array_equal(msg[i], incoming(changed, cuts, w)[i])


def test_invalid_and_reducible_context():
    assert np.allclose(kernel(np.zeros((2, 2))), 1)
    with pytest.raises(ValueError):
        kernel([[1, 0], [-1, 2]])
    v = probabilities([[9, 4, 5], [7, 6, 7]], [False, True, True], 1)
    assert v[:, 0].sum() == 0
    assert np.array_equal(v.argmax(-1), [2, 2])
    with pytest.raises(ValueError):
        incoming(v, [0, 0], np.eye(3))
    with pytest.raises(ValueError):
        normal([[1, -0.5]])
    with pytest.raises(ValueError):
        exchange([v], [v])


def mark(x, line=0):
    return Glyph.from_image(
        Image.new("RGBA", (16, 16), (x, 22, 3, 127)), box=(x, 5, x + 16, 21), line=line
    )


def test_chains_and_distinct_donor():
    assert list(chains([mark(0), mark(47), mark(96), mark(112, 1)])) == [True, False, True, True]
    v1 = np.array([[1.0, 1.0], [2.0, 1.0]])
    v2 = np.array([[1.0, 4.0]])
    arr = exchange([v1, np.empty((0, 2)), v2], [v1, np.empty((0, 2)), v2])
    assert np.allclose(arr[0], normal([[1, 4], [2, 4]]))
    assert np.allclose(arr[2], normal(v2))
    assert arr[1].shape == (0, 2)


def test_gallery_and_unencoded_crop():
    a, b, c = mark(10), mark(19), mark(47)
    f = Folio((a, b))
    net = Eye()
    assert 10000 < sum(x.numel() for x in net.parameters()) < 1500000
    reader = Lexicon(net, np.zeros((K, K)), 1, 0.5, {0: c, 1: a})
    z = probabilities(np.eye(2, K), reader.active, 1.0)
    seen = reader.emit(f, z)
    assert seen.original is f and seen.classes == (1, 2)
    assert seen.examples == Folio((c.anonymous(), a.anonymous()))
    assert len(seen.packet) == 8 and seen.examples.cells[0].text is None
    assert reader.read(Folio(())).examples == Folio(())
    assert set(reader.read(f).classes).issubset({1, 2})
    assert representatives([1, 1, 1, 0], [[1], [0.6], [0], [0]]) == {1: 1, 0: 3}


def test_context_cannot_cross_absence_or_repeat(tmp_path):
    data = tmp_path / "example.csv"
    data.write_text(
        "segm_idx,tablet_CDLI,view_desc,rec_idx,line_idx,pos_idx,train_label,mzl_label,status\n"
        + "\n".join(
            f"0,{name},A,0,1,{i},{j},{j*2},{s}"
            for name in ("P000001", "P000002", "P000001a")
            for i, j, s in [
                (0, 1, 1),
                (1, 1, 2),
                (1, 2, 2),
                (2, 2, 2),
                (3, 1, 1),
                (4, 1, 0),
                (5, 1, 2),
                (7, 1, 2),
            ]
        )
    )
    seq, count = extract([data], {"P000002"})
    a, t = transitions(seq, {1, 2}, {1: "2", 2: "4"})
    assert a.sum() == 1 and a[1, 0] == 1 and t["types"] == 2
    assert count["in_panel"] == 8 and count["unnumbered"] == 8 and count["conflict"] == 1


def test_calibration_recovery_and_lightweight_gallery(tmp_path):
    import torch
    from research.train_stream_clay_order import assess, package
    from radial.stream_clay_context import restore, evaluate, images

    net = Eye().eval().to(memory_format=torch.channels_last)
    demo = [mark(0), mark(10), mark(20), mark(30)]
    y = np.array([4, 7, 4, 11])
    starts = np.array([True, False, True, False])
    pairs = np.eye(K)
    group = (demo, y, starts, [4])
    o = evaluate(net, *images(demo))[0]
    stats = assess(o, y, np.bincount(y, minlength=K) > 0, starts, pairs)
    folder = tmp_path / "out"
    result, train = package(net, o, group, group, pairs, stats, folder)
    assert train.shape == (4, 192) and result["slots"] == 3
    model = restore(folder, result["bank"])
    assert set(model.read(Folio(tuple(demo))).classes).issubset(set(y + 1))
    with pytest.raises(ValueError):
        restore(folder, "0" * 64)
