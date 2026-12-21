import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import subject_patches, ink
from research.visible_subject import sources, companions as c, fit, study as s


def picture(v):
    return Image.fromarray(v.astype(np.uint8))


def test_moments():
    x = np.full((3, 5), 10.0)
    y = x.copy()
    y[0, 3] += 2
    y[2, 1] += 4
    a, b = picture(x), picture(y)
    r = c.response(a, b)
    assert r == (20, 76, 84)
    assert r == c.response(b, a) and c.centre(r) == (1.9, 2.1)
    light = np.arange(15).reshape(3, 5)
    assert c.centre(
        c.response(picture(2 * x + light), picture(2 * y + light))
    ) == c.centre(r)
    assert c.response(a, a) is None
    with pytest.raises(ValueError):
        c.response(a, Image.new("L", (3, 5)))
    with pytest.raises(ValueError):
        c.centre((0, 0, 0))


def test_index(tmp_path, monkeypatch):
    names = tuple("木水日日")
    monkeypatch.setattr(subject_patches, "ready", lambda: names)
    cache = tmp_path / "atlas.npz"
    count, digest = subject_patches.create(cache)
    assert count == len(names)
    restored = subject_patches.restore(cache, digest)
    assert set(restored.names) == set(names)
    with pytest.raises(ValueError):
        subject_patches.load(cache, "xx")
    with pytest.raises(FileExistsError):
        subject_patches.create(cache)


def test_pairs(tmp_path):
    excluded = set("水天山木")
    sources.verify_forms()
    meta = c.write(tmp_path, excluded, None, n=8)
    assert meta["by_language"] == {"en": 4, "zh": 4} and meta["varied_excluded"] == 0
    path = c.check(tmp_path / c.NAME, 8)
    loader = fit.PhotoBatch(path)
    with np.load(path) as fields:
        assert loader.targets.shape == (16, 2)
        assert fields["centres"].shape == loader.targets.shape
        for j, (rec, images) in enumerate(c.generate(excluded, 8)):
            assert rec["rgb"] == [ink.visual_hash(x) for x in images]
            assert not excluded.intersection(rec["subjects"])
            assert len(set(rec["subjects"])) == 2
            assert np.allclose(
                loader.targets[2 * j : 2 * j + 2], c.centre(c.response(*images))
            )
            assert all(
                np.array_equal(loader.planes[2 * j + k], c.spot_ink.sample(im))
                for k, im in enumerate(images)
            )


def test_steps():
    assert fit.STEPS == 12288 and fit.STEPS * fit.BATCH == 2 * s.N * fit.PASSES
    assert fit.rate(512) == 0.002 and fit.rate(12288) == 0.00005
    with pytest.raises(ValueError):
        fit.rate(0)
