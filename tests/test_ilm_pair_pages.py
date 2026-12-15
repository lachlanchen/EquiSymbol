from collections import Counter
from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageDraw
from research import ilm_pair_pages as p


def row():
    return dict(id="r", query="O'Test, L.", negative="Other Name")


def projected():
    return dict(id="r", date=dict(index=64, hit=1), heading=dict(index=1, hit=1))


def test_question_order_and_erasure():
    people = [row()]
    ids, x, lengths, y = p.prompts(p.Press(), people, compare=True)
    assert len(ids) == 32 and y.shape == (0, 2)
    for i in range(0, 32, 8):
        assert [j["view"] for j in ids[i : i + 8]] == [v for v in p.VIEWS for r in p.KEYS]
        assert [j["role"] for j in ids[i : i + 8]] == list(p.KEYS) * 4
        assert np.array_equal(lengths[i : i + 2], lengths[i + 4 : i + 6]) and np.array_equal(
            lengths[i : i + 2], lengths[i + 6 : i + 8]
        )
        assert not x[i + 6 : i + 8, :, :256].any()
        assert x[i + 4 : i + 6, :, :256].any() and not np.array_equal(x[i : i + 2], x[i + 4 : i + 6])
        if ids[i]["form"] in p.FAMILIAR:
            assert lengths[i] == lengths[i + 1]
            assert ids[i + 6]["query"] == ids[i + 7]["query"]
            assert ids[i]["query"] != ids[i + 1]["query"]


def test_missing_is_not_absent():
    a, b = projected(), projected()
    b["heading"]["hit"] = 0
    ids, x, lengths, y = p.prompts(p.Press(), [row(), row()], [a, b], True)
    assert len(ids) == 64
    assert np.array_equal(y[:32], np.tile([[64, 1], [1, 64], [-2, -2], [-2, -2]], (8, 1)))
    assert np.array_equal(y[32:], np.tile([[64, -1], [-1, 64], [-2, -2], [-2, -2]], (8, 1)))
    assert min(lengths) > 0
    with pytest.raises(ValueError):
        p.targets(a, "blank", 0)
    with pytest.raises(ValueError):
        p.Press()("X" * 81)


def test_course_once_per_person_each_epoch():
    sample = [dict(subjects=["1", "2"], n=12), dict(subjects=["3"], n=0), dict(subjects=["4"], n=9)]
    order = p.schedule(sample)
    assert p.schedule(sample) == order != p.schedule(sample, p.SEED + 1)
    assert len(order) == 72
    for a in range(0, 72, 3):
        assert sorted((i, j) for i, j, k in order[a : a + 3]) == [(0, 0), (0, 1), (2, 0)]
    for a in range(0, 72, 24):
        assert Counter(order[a : a + 24]) == Counter(
            (i, j, k) for i, j in [(0, 0), (0, 1), (2, 0)] for k in range(8)
        )


def test_preserve_held_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "DIRECTORY", Path(tmp_path))
    file = p.file(1)
    file.parent.mkdir()
    ids, x, lengths, y = p.prompts(p.Press(), [row()])
    np.savez_compressed(
        file,
        page=np.ones((3, 268), np.uint8),
        lines=np.zeros(3),
        boxes=np.zeros((3, 4)),
        prompts=x,
        sizes=lengths,
        labels=y,
    )
    assert p.stored(1, p.sha(file), training=False)[0].labels.size == 0
    with pytest.raises(ValueError):
        p.stored(1, p.sha(file), training=True)
    with pytest.raises(ValueError):
        p.stored(1, "x", training=False)


def test_crop_parity_with_original():
    im = Image.new("RGBA", (500, 340), "white")
    draw = ImageDraw.Draw(im)
    for i in range(10):
        draw.text(
            (20, i * 31 + 5), "Learning from arbitrary marks on the page.", fill="black", font_size=15
        )
    sensor = p.train_pairs.camera("phase")
    tape = sensor.stream(im)
    a, q = p.ink.ribbon(tape)
    b, key = p.field(im, p.learn.boxes(tape), q)
    assert a.shape[0] > 50 and np.array_equal(a, b) and key == tape.visual.fingerprint
