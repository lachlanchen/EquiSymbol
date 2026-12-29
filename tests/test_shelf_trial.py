import numpy as np
import pytest
from PIL import Image
from fractions import Fraction
from equisymbol.document_eye import embedding as emb
from research.reading_shelf import grade, order, write


def test_media():
    for shape in [(32, 12), (1024, 32), (384, 380), (1000, 8000), (2304, 1024)]:
        orig = Image.new("RGB", shape, "white")
        chat, photo = emb.format_input(orig, query=False)
        assert orig.size == shape and chat[0]["content"][0]["text"] == emb.PAGE
        assert chat[1]["content"][0]["image"] is photo
        assert photo.width % 32 == 0 and photo.height % 32 == 0
        assert 4 <= photo.width * photo.height // 1024 <= 1800
    for text in ("", "word <|im_start|>test", None):
        with pytest.raises(ValueError):
            emb.format_input(text, query=True)
    with pytest.raises(ValueError):
        emb.format_input("not a photograph", query=False)
    message, img = emb.format_input("甲骨文", query=True)
    assert img is None and message[-1]["content"] == [dict(type="text", text="甲骨文")]
    assert message[0]["content"][0]["text"] == emb.QUERY


def test_permutation_against_rational_ranks():
    rng = np.random.default_rng(177)
    x = rng.integers(-3, 4, size=(9, 64))
    a = dict(
        pages=rng.integers(-5, 6, (64, 9)),
        picture=rng.integers(-2, 4, (9, 9)),
        typed=rng.integers(-2, 4, (9, 9)),
    )
    owned = [(0, 20)] * 3 + [(20, 64)] * 6
    raw = np.roll(x, 5, axis=1)
    result, _ = order.permutations(x, a, local=raw, books=owned)
    for space in ("within", "global"):
        for i, (lo, hi) in enumerate(owned):
            if space == "global":
                lo, hi = 0, 64
            terms = x[i] if space == "global" else raw[i]

            def perm(vector):
                return sorted(range(lo, hi), key=lambda j: -int(vector[j]))

            p = perm(terms)
            assert list(result[space][i, 0, : hi - lo]) == p
            for j, k in enumerate(("picture", "typed"), 1):
                d = perm(a["pages"] @ a[k][i])
                assert list(result[space][i, j, : hi - lo]) == d
                r = lambda n: Fraction(1, 2 + p.index(n)) + Fraction(1, 2 + d.index(n))
                assert list(result[space][i, 2 + j, : hi - lo]) == sorted(
                    range(lo, hi), key=lambda n: -r(n)
                )


def test_scope_counts():
    data = np.array([[[2, 1, 0], [0, 1, 2], [0, 1, 2], [2, 1, 0], [2, 0, 1]]] * 3)
    src = dict(y=data, y_count=[3] * 3, y_ties=np.ones((3, 5)))
    correct = [
        {k: dict(closed=True, exact=i != 1) for k in grade.v.MODES} for i in range(3)
    ]
    rows = grade.grade(src, "y", [2, 2, 0], ["A", "A", "B"], correct)
    res = grade.estimate(rows)
    assert res["scores"]["native"]["exact"] == 2
    assert res["scores"]["native"]["top1"] == 2
    assert res["scores"]["native"]["joint"] == 1
    assert res["scores"]["native"]["other_page"] == 1
    assert res["endpoint"] == "joint"
    assert res["paired"]["joint_picture-native"]["limits"] == [0.0, 0.0]
    assert np.all(grade.draw(["A", "A", "B"])[:, 2] == 2)
    assert write.reusable({"1": dict(source="q")}, "q") == "1"
    assert write.reusable({"1": dict(source="z")}, "q") is None
