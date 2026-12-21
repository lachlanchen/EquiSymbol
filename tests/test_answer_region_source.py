from io import BytesIO
import pytest
import numpy as np
from PIL import Image
from research.answer_region import source as data


def test_no_labels_or_leaked_questions():
    class Safe(dict):
        def __getitem__(self, k):
            assert k in ("question", "width", "height")
            return super().__getitem__(k)

    x = Safe(
        width=60, height=72, question="What?", answers=["hidden"], answer_grounding=[4]
    )
    key = "VizWiz_val_99999999.jpg"
    rec = data.select("val", key, x, 3)
    assert rec == dict(
        split="val", ordinal=3, member="val/" + key, question="What?", size=[60, 72]
    )
    for s in ["test", "train"]:
        with pytest.raises(ValueError):
            data.select(s, key, x, 4)
    with pytest.raises(ValueError):
        data.training_mask(None, rec)
    with pytest.raises(ValueError):
        data.training_mask(None, dict(rec, split="train"))


def test_image_screen_and_exchange(monkeypatch):
    val = [
        dict(rgb=k, question=q, ordinal=i, split="val")
        for i, (k, q) in enumerate(
            zip("aabc", ["Do you?", " do You?", "What's here?", " How?"])
        )
    ]
    train = [dict(ordinal=i, rgb=k, split="train") for i, k in enumerate("dadd")]
    monkeypatch.setattr(data.s, "TRAIN", 4)
    monkeypatch.setattr(data.s, "VALID", 4)
    retained, others = data.partition(train + val)
    assert others == val and [r["ordinal"] for r in retained] == [0, 2, 3]
    crossed = data.order(val, 3)
    assert [r["donor"] for r in crossed] == [2, 2, 3, 0]
    assert [r["inspect"] for r in crossed] == [True, False, True, True]
    with pytest.raises(ValueError):
        data.order(val[:2], 1)
    with pytest.raises(ValueError):
        data.order(val, 4)
    with pytest.raises(ValueError):
        data.partition(train + val[::-1])


def test_unrotated_binary_geometry_and_zeros():
    def encode(array):
        fd = BytesIO()
        Image.fromarray(np.uint8(array)).save(fd, "PNG")
        return fd.getvalue()

    a = [[0, 0, 255], [255, 0, 255]]
    assert data.mask(encode(a), (3, 2)).tolist() == (np.asarray(a) != 0).tolist()
    assert not data.mask(encode([[0]]), (1, 1)).any()
    with pytest.raises(ValueError):
        data.mask(encode(a), (2, 3))
    with pytest.raises(ValueError):
        data.mask(encode([[35]]), (1, 1))
    exif = Image.Exif()
    exif[274] = 6
    fd = BytesIO()
    Image.new("RGB", (3, 2), "black").save(fd, "JPEG", exif=exif)
    img, orient = data.decode(fd.getvalue(), dict(size=[3, 2]))
    assert img.size == (3, 2) and orient == 6


def test_phone_rotates_once_into_published_mask_axes():
    fixture = Image.fromarray(
        np.arange(28 * 45, dtype=np.uint8).reshape(28, 45)
    ).convert("RGB")
    for code in [1, 6, 8]:
        fd = BytesIO()
        exif = Image.Exif()
        exif[274] = code
        fixture.save(fd, "JPEG", exif=exif)
        data0 = fd.getvalue()
        if code != 6:
            with pytest.raises(ValueError):
                data.decode(data0, dict(size=[28, 45]))
            continue
        upright, tag = data.decode(data0, dict(size=[28, 45]))
        assert upright.size == (28, 45) and tag == 6
        assert upright.getexif().get(274, 1) == 1
        assert data.ink.photo(data0).tobytes() == upright.tobytes()
        with Image.open(BytesIO(data0)) as coded:
            reference = np.rot90(np.asarray(coded), -1)
        assert np.array_equal(np.asarray(upright), reference)
        with pytest.raises(ValueError):
            data.decode(data0, dict(size=[28, 46]))
