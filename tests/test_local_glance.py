from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from equisymbol.local_glance import (
    Seat,
    Field,
    CAP,
    STEPS,
    penalty,
    layer,
    rotate,
    N,
    ROWS,
    COLS,
    EXT,
    Glass,
    Camera,
)
from equisymbol import side_camera


def test_never_need_to_query_at_cap_and_keep_old_on_ties():
    z = Seat.choose(np.array([CAP, CAP + 1, 0]), 2)
    assert list(z.near) == [2]
    val = np.array([0.0, 0.0, np.inf])
    assert z.add(val, 16) == z.add(val, 16, full=True) == 2
    z = Seat.choose(np.array([CAP - 1, CAP - 1, 0]), 2)
    assert z.add(val, 16) == 0
    z = Seat.choose(np.array([10, 10, 10]), 2)
    assert z.at == 2 and z.add(val, 0) == 2 and z.add(val, 16) == 0


def test_full_against_sparse_and_brute():
    gen = np.random.default_rng(589)
    for _ in range(20):
        n = 31
        price = gen.integers(0, 2 * CAP, n)
        d = gen.random(n) * 30
        d[4] = np.inf
        z = Seat.choose(price, 1)
        for k in STEPS:
            costs = price + np.array(
                [round(min(CAP, k * 512 * x)) if k else 0 for x in d]
            )
            ref = min(range(n), key=lambda j: (costs[j], j != z.at, j))
            assert z.add(d, k) == ref == z.add(d, k, full=True)
    with pytest.raises(ValueError):
        z.add(d, -1)


def test_single_unavailable_winner_and_displaced_crop():
    costs = np.array([1.0, 3.0, np.inf])
    np.testing.assert_equal(penalty(costs, 0), np.zeros(3))
    np.testing.assert_equal(penalty(costs, 1), [512, 1536, CAP])
    assert rotate([]) == [] and rotate([2]) == [2]
    z = Seat.choose(np.array([13, 13, 13]), 2)
    f = Field(
        None,
        [],
        np.array([9, EXT + 2, 10, EXT + 2]),
        [],
        {1: z, 3: z},
        {1: costs, 3: costs[[1, 0, 2]]},
    )
    assert f.read(16, "look", check=True).tolist() == [9, EXT, 10, EXT + 1]
    assert f.read(16, "shift", check=True).tolist() == [9, EXT + 1, 10, EXT]
    assert f.read(16, "dense").tolist() == [9, EXT + 2, 10, EXT + 2]
    assert f.read(0, "shift").tolist() == f.codes.tolist()


def test_every_original_choice_and_hole():
    gen = np.random.default_rng(1234)
    for scale in (0, 0.9, 6, 80):
        src = gen.integers(N - 1, size=4, dtype=np.int32)
        fields = tuple(scale * gen.normal(size=(4, k)) for k in (ROWS, COLS))
        logits = scale * gen.normal(size=(4, N)).astype(np.float32)
        logits[:, N - 1] = -np.inf
        expected = side_camera.choose(src, fields, logits, N - 1)
        seats = list(layer(src, fields, logits, N - 1))
        assert [s.at for s in seats] == expected.tolist()
        assert all(N - 1 not in s.near for s in seats)


def test_cross_encoder_dispatch_and_integrity(tmp_path):
    with pytest.raises(ValueError, match="Changed shape"):
        p = tmp_path / "reader.json"
        p.write_bytes(b"{}")
        Glass.load(p, "0" * 64, None)
    with pytest.raises(ValueError, match="CPU"):
        Camera(SimpleNamespace(device="cuda"), None, None, 0)


def test_analyze_does_not_offer_an_unnamed_glyph():
    class Decoder:
        hole = N - 1

        def __call__(self, words):
            out = torch.zeros((1, len(words[0]), N))
            out[:, :, -1] = -torch.inf
            return out

    mask = np.ones(N, bool)
    mask[2] = False
    sensor = SimpleNamespace(
        device="cpu", register_ids=list(range(EXT + N - 1)) + [-1], register=()
    )
    camera = Camera(sensor, Decoder(), SimpleNamespace(support=mask), 3)
    path = np.array([0, 1, 1, EXT + 2, 0, EXT + N - 1, EXT + 3, 0])
    tally = Counter()
    base, sites = camera.analyze(
        path, [np.zeros((len(path), n)) for n in (ROWS, COLS)], None, tally
    )
    assert base.tolist() == [1, EXT + 2, EXT + N - 1, EXT + 3]
    assert list(sites) == [3]
    assert tally == dict(sites=2, no_template=1)
