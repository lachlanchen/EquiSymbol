from PIL import Image
import numpy as np
import pytest
from research.answer_region import emit, seal
from research.visual_dialogue import common as c


def test_translated_mask_matches_exact_pixel_count():
    im = Image.new("RGB", (7, 5), (12, 22, 31))
    support = np.zeros((5, 7), bool)
    support[2:, 3:] = True
    result, ov = emit.altered(im, support, True)
    assert np.all(np.asarray(result)[4, 6] == 127)
    assert np.all(np.asarray(result)[0, 0] == 127)
    assert np.all(np.asarray(result)[3, 4] == [12, 22, 31])
    assert (np.asarray(result)[:, :, 0] == 127).sum() == 12 and ov == 1
    for mask in [np.ones_like(support), np.zeros_like(support)]:
        _, n = emit.altered(im, mask, True)
        assert n == mask.sum()
    assert np.all(np.asarray(im)[0, 0] == [12, 22, 31])


def test_independent_response_and_replay():
    r = seal.r
    rng = np.random.default_rng(7)
    for hw, size in [
        ((1, 1), (17, 20)),
        ((7, 3), (73, 19)),
        ((4, 8), (14, 7)),
        ((24, 18), (180, 259)),
    ]:
        x = rng.normal(size=(2, np.prod(hw), r.HEADS)).astype("<f2")
        w = {k: rng.normal(size=r.length(k)) * 0.05 for k in r.ARMS}
        main, info = emit.infer(x, hw, size, w)
        info = c.orjson.loads(c.orjson.dumps(info))
        fields = seal.check_maps(x, hw, size, info, w)
        assert np.array_equal(main, seal.full(fields["paired"], size))
        reconstructed = seal.maps(x, hw, w)
        for k in emit.ARMS:
            t = "paired" if k == "cut" else k
            p = r.solve(x, hw, w[t], t, cut=k == "cut")
            np.testing.assert_allclose(
                p.probability, reconstructed[k], rtol=0, atol=1e-12
            )
        info["paired"]["pixel"] = "altered"
        with pytest.raises(ValueError):
            seal.check_maps(x, hw, size, info, w)
    assert seal.compare([1, 2, 3], [1, 2]) == dict(
        requests=1, same=0, decisions=3, equal=2
    )


def test_independent_binary_grid():
    for size in [(113, 43), (7, 2), (8, 66)]:
        for n in (1, 2, 4, 5, 8):
            sites = np.arange(2 * n).reshape(2, n)
            np.testing.assert_array_equal(
                seal.full(sites, size), emit.r.expand(sites, size)
            )


def test_closure_checks_every_block(monkeypatch):
    monkeypatch.setattr(seal.s, "read", lambda *a: dict(parts=[dict(first=0)]))
    with pytest.raises(ValueError):
        seal.archive("wrong")
