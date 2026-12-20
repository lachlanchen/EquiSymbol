import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import anchors as a


def shape(seed):
    v = np.full((36, 28), 255, np.uint8)
    rng = np.random.default_rng(seed)
    v[5:30, 1:26] = rng.choice([0, 255], size=(25, 25), p=[0.27, 0.73])
    return v


def scene(*ids):
    pic = Image.new("RGB", (256, 96), "white")
    for j, i in enumerate(ids):
        pic.paste(Image.fromarray(shape(i)), (67 + j * 73, 32 - j * 15))
    return pic


def model(keys, ids):
    return a.Index(keys, np.stack([shape(i) for i in ids]))


@pytest.mark.parametrize("names", ["abc", "aba"])
def test_bound(names):
    index = model(names, [1, 2, 3])
    photo = scene(3)
    n, xy, windows = a.proposals(photo)
    u = a.unit(windows)
    assert n > 1
    bound = a.group(u) @ index.small.T
    exact = u @ index.full.T
    assert (exact <= bound + 1e-12).all()
    res = index.search(photo)
    assert res.title == names[-1] and res.location == (81, 50)
    assert res.score == pytest.approx(1.0)
    assert all(
        res.other_upper + 1e-12 >= exact[:, j].max()
        for j in range(len(names))
        if names[j] != names[-1]
    )
    candidate = a.point(photo, res)
    assert candidate.crop.rgba == photo.crop(candidate.box).convert("RGBA").tobytes()


def test_different_and_same_labels():
    photo = scene(3)
    assert model("ab", [3, 3]).search(photo).state == "ambiguous"
    assert model("aa", [3, 3]).search(photo).title == "a"
    assert model("aa", [1, 3]).search(scene(1, 3)).title == "a"
    assert model("ab", [1, 3]).search(scene(1, 3)).state == "ambiguous"
    assert model("a", [1]).search(scene()).state == "empty"


def test_guard(monkeypatch):
    index = model("ab", [1, 2])
    assert index.search(scene(4)).title is None
    monkeypatch.setattr(a, "MAX_SURVIVORS", 0)
    assert index.search(scene(1)).state == "capacity"
    monkeypatch.setattr(a, "MAX_PROPOSALS", 1)
    assert index.search(scene(1)).state == "overfull"
