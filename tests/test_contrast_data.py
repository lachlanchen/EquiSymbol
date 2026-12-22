"""Source-only fixtures. No evaluation question or held-out response is accessed."""

from io import BytesIO
from hashlib import sha256
from types import SimpleNamespace as NS

from PIL import Image
import numpy as np
import pytest

from radial.ilm.tokens import Pieces
from equisymbol.visual_dialogue import contrast_input as ui, positioned
from research.question_contrast import corpus as a, project as b, study as s


def test_question_only_reader():
    r = """[{'question': "name?", 'answer': invalid_field(0)}]"""
    got = a.cases(r, False)[0]
    assert set(got) == {"n", "sha", "q"} and got["q"] == "name?"
    with pytest.raises(ValueError):
        a.cases(r, True)
    duo = a.cases(
        """[{'question':'no','answer':['','2']},{'question':'no','answer':'3'}]""", True
    )
    assert a.first(duo) == duo[:1] and duo[0]["answer"] == "2"
    longer = [dict(q=str(i)) for i in range(5)]

    def ranks(row):
        return sha256(b"contrast/469/question/" + row["q"].encode()).digest()

    assert a.first(longer[::-1]) == sorted(longer, key=ranks)[:2]


def test_picture_order_and_exclusion(monkeypatch):
    monkeypatch.setattr(s, "LANG", ("first", "second"))
    monkeypatch.setattr(s, "EXTRA", 2)

    def make(i, src, lang):
        return dict(
            source=src,
            i=i,
            lang=lang,
            questions=[dict(q=f"q{j}", key=f"{i}/{j}") for j in (0, 1)],
        )

    p = [
        make(i, *it)
        for i, it in enumerate(
            [
                ("b", "first"),
                ("a", "first"),
                ("a", "first"),
                ("b", "second"),
                ("c", "second"),
                ("d", "first"),
            ]
        )
    ]
    controls = a.evaluation(p)
    assert controls["0/1"]["donor"] == 1 and controls["1/0"]["donor"] == 0
    assert controls["3/0"]["donor"] == 4 and controls["5/1"]["donor"] is None
    assert "2/1" not in controls and len(controls) == 10
    pool, loss = a.eligible(p, [dict(source="b")])
    assert [x["i"] for x in pool] == [1, 4, 5] and loss == {
        "also_test": 2,
        "repeated_image": 1,
    }
    assert [x["i"] for x in a.alternate(pool, 4)] == [1, 4, 5]


def test_views():
    line = "من صنع هذه الساعة؟"
    q, meta = positioned.shape(line)
    assert meta["rtl"] > 0
    img = q.image()
    p = BytesIO()
    img.save(p, format="PNG")
    unframed = Pieces((line.encode()[:3], line.encode()[3:]))
    for it in (line, p.getvalue(), q, unframed, img):
        assert ui.plane(it).tobytes() == img.tobytes()
    assert line not in ui.picture_turn(True)[-1]
    assert line in ui.text_turn(line)[-1]
    assert a.identity(img) == a.identity(a.image(p.getvalue()))
    assert a.identity(Image.fromarray(np.zeros((32, 64), np.uint8))) != a.identity(
        Image.fromarray(np.zeros((64, 32), np.uint8))
    )


def test_eligibility():
    fake = NS(encode=lambda x: tuple(ord(v) for v in x))
    assert b.candidate(dict(answer=None), fake) == (None, "empty_target")
    words, err = b.candidate(dict(answer="!" * 47), fake)
    assert not err and words[-1] == 151645 and len(words) == 48
    assert b.candidate(dict(answer="!" * 48), fake) == (None, "over_length")
