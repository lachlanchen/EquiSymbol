import numpy as np
from PIL import Image
import pytest
from research.follow_ink import paper as p


def test_piece_splits():
    raw = "手A水".encode()
    assert p.pieces("手A水", [raw[:2], raw[2:6], raw[6:]]) == [(0, 1), (0, 3), (2, 3)]
    with pytest.raises(ValueError):
        p.pieces("手", [b"a"])
    assert p.pieces("a b", [b"a", b" b"]) == [(0, 1), (1, 3)]


def test_full_page_uniform_and_discrete_mass():
    assert p.weights([(0, 0, 103, 99)], (103, 99), 2, 2) == [
        [i, 0.25] for i in range(4)
    ]
    assert p.weights([(4, 1, 9, 3)], (10, 8), 2, 2) == [[0, 0.2], [1, 0.8]]
    assert p.weights([(0, 0, 1, 1), (9, 9, 10, 10)], (10, 10), 3, 4) == [
        [0, 0.5],
        [11, 0.5],
    ]
    with pytest.raises(ValueError):
        p.weights([(1, 1, 11, 10)], (10, 10), 3, 3)


@pytest.mark.parametrize(
    "lang,t",
    [
        ("zh", "星期五下午三点到达广州南站。"),
        ("en", "He will arrive at Central Station on Friday at 3pm."),
        ("de", "Für München, wie spät ist es?"),
        ("es", "¿A qué hora se abre la estación?"),
    ],
)
@pytest.mark.parametrize(
    "train,key",
    [(True, "01020304"), (True, "ff" * 4), (False, "ff" * 4), (False, "00103020")],
)
def test_full_print_covers_ink(train, key, lang, t):
    text = t * 5
    sheet = p.draw(text, lang, train, key)
    check = np.asarray(sheet.image)[:, :, 0] < 100
    for char, box in zip(text, sheet.boxes, strict=True):
        x, y, r, b = box
        if not char.isspace():
            assert check[y:b, x:r].any()
    cover = Image.new("1", sheet.image.size)
    for box in sheet.boxes:
        cover.paste(1, box)
    assert not (check & ~np.asarray(cover)).any()
    assert sheet.image.tobytes() == p.draw(text, lang, train, key).image.tobytes()
