import pytest
import numpy as np
from itertools import product

from research import stream_reply_spans as r
from research import stream_visual_dialogue as d
from radial.stream_dialogue import Turn, encode_turn
from radial import stream_codec as c


@pytest.fixture(scope="module")
def teacher():
    known = np.ones(d.END, np.uint8)
    known[ord("𡚾")] = 0
    return r.Teacher(known)


def compare(teacher, source, dest):
    x = [*map(ord, source), d.END + 3]
    y = [*map(ord, dest), d.END]
    got, summary = teacher.one(x, y)
    assert got == teacher.independent(x, y)
    assert summary[0] == len(got) and summary[1] + summary[3] + summary[7] == len(y)
    return got[:-1]


def test_many(teacher):
    vocabulary = "a水𡚾"
    for n, m in ((1, 2), (2, 1), (4, 3), (3, 4)):
        for word in product(vocabulary, repeat=n):
            for text in product(vocabulary, repeat=m):
                compare(teacher, word, text)


def test_selection(teacher):
    assert compare(teacher, "atrain train", "train)")[0] == [r.LIFT, 0, 1, 5]
    assert compare(teacher, "train traind", "traind)")[0] == [r.LIFT, 0, 6, 11]
    assert compare(teacher, "éa", "éa+")[0] == [r.LIFT, 0, 0, 1]
    assert compare(teacher, "r123", "123!")[:3] == [[r.DRAW, ord(z), 0, 0] for z in "123"]
    assert compare(teacher, "r123", "123") == [[r.LIFT, 0, 1, 3]]
    assert compare(teacher, "春风", "春风！")[0] == [r.LIFT, 0, 0, 1]
    assert compare(teacher, "𡚾", "𡚾。")[0] == [r.LIFT, 0, 0, 0]
    assert compare(teacher, "龍" + "x" * 900, "x" * 900) == [[r.LIFT, 0, 1, 900]]
    assert compare(teacher, "abdc", "a") == [[r.LIFT, 0, 0, 0]]


def test_controls(teacher):
    code = d.END
    src = [65, code, 66, code + 2, 65, code + 3]
    dst = [code + 12, 65, 66, code + 8, 65, code]
    actual, _ = teacher.one(src, dst)
    assert actual == teacher.independent(src, dst)
    assert [v[0] for v in actual] == [r.FIND, r.DRAW, r.DRAW, r.BREAK, r.LIFT, r.HALT]
    with pytest.raises(ValueError):
        teacher.one(src, dst[:-1])
    with pytest.raises(ValueError):
        teacher.one(src, [code + 2, code])


def test_original_storage(teacher):
    a = d.Archive()
    data = [c.START]
    for turn in [Turn("user", "春风马蹄疾"), Turn("assistant", "春风abc。")]:
        data.extend(encode_turn(a.codec, turn, flags=True))
    p = np.array(data, dtype=np.uint16)
    original, answered = a.independent(p)
    info, _ = a.index(p, np.array([[0, len(data), 1]], np.uint32), np.zeros((2, d.PAD + 1), np.uint64))
    reader = r.ProgramReader(p, teacher.known, a)
    body, stats = teacher.one(original, answered)
    assert reader.pack(info).tolist() == [stats]
    x, y = reader.pack(info, 12, 9)
    assert x[0, : len(original)].tolist() == original and (x[0, len(original) :] == d.PAD).all()
    assert y[0, : len(body)].tolist() == body and (y[0, len(body) :, 0] == r.IGNORE).all()
    with pytest.raises(ValueError):
        reader.pack(info, 12, 2)
