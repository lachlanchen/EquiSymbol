from copy import deepcopy
import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import ink
from research.paired_erasure import read, study as s, verify


def trial():
    pixels = np.arange(64 * 96 * 3, dtype=np.uint8).reshape(64, 96, 3)
    page = Image.fromarray(pixels)
    pair = [
        dict(
            id=k,
            visual=ink.visual_hash(page),
            grid=[2, 3],
            regions=dict(
                across=dict(box=[1, 0, 31, 17]),
                address=None if i else dict(box=[0, 3, 11, 11]),
            ),
        )
        for i, k in enumerate(s.KEYS)
    ]

    def ask(x, digest, q):
        assert digest == ink.visual_hash(x)
        return dict(
            visual=digest,
            grid=[2, 3],
            question=q,
            prompt=s.c.digest(s.paper.QUESTIONS[q]),
            limit=64,
        )

    v, c = read.plan(page, pair, ask)
    assert len(c) == 6 and len(v) == 4 and v[0]["indices"] == v[1]["indices"]
    return pixels, pair, v, c


def test_replay_all_pixels_and_identity():
    args = trial()
    status = verify.audit(*args)
    assert status["across"] == dict(
        missing=0, equal=1, overlap=1, unequal_area=0, same_rgb=1, identity=0
    )
    assert status["address"] == dict(
        missing=1, equal=0, overlap=0, unequal_area=1, same_rgb=0, identity=1
    )
    p = Image.fromarray(args[0])
    out = read.erase(p, [0, 0, 1, 1])
    assert p.getpixel((0, 0)) == (0, 1, 2) and out.getpixel((0, 0)) == (255,) * 3
    assert out.getpixel((1, 0)) == p.getpixel((1, 0))
    assert out.getpixel((0, 1)) == p.getpixel((0, 1))


@pytest.mark.parametrize(
    "box", [[0, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 33, 1], [0, 0, 1, 1.0]]
)
def test_bad_area(box):
    with pytest.raises(ValueError):
        read.erase(Image.new("RGB", (32, 32)), box)


def test_question_swaps_altered_ink_and_wrong_limits_fail():
    args = trial()
    for damage in range(8):
        a, b, v, c = deepcopy(args)
        if damage == 0:
            v[0]["indices"].reverse()
        if damage == 1:
            c[0]["question"] = s.KEYS[1]
        if damage == 2:
            a[17, 17, 2] ^= 1
        if damage == 3:
            c[1]["grid"] = [3, 2]
        if damage == 4:
            c[1]["limit"] = 63
        if damage == 5:
            c.append(c[1])
        if damage == 6:
            v[0]["visual"] = c[5]["visual"]
        if damage == 7:
            b[0]["regions"]["across"]["box"] = [0, 0, 31, 17]
        with pytest.raises(ValueError):
            verify.audit(a, b, v, c)


def test_no_overlap_if_touching():
    assert not verify.geometry([0, 0, 3, 3], [3, 0, 5, 3])["overlap"]
