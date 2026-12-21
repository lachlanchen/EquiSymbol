import math
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import square_lines as q, shape_names, ink
from radial.stream_folio import Folio


def test_no_implicit_left_margin():
    strip = np.zeros((15, 27), dtype=np.uint8)
    assert q.seams(strip) == [0, 27]
    strip = np.zeros((18, 56), dtype=np.uint8)
    strip[:, 27:29] = 255
    assert q.seams(strip) == [0, 28, 56]


def synthetic():
    phrases = [
        "河流汇入了大海，云浮在了空中。",
        "车站那边的人去哪里了？",
        "陌上花开，可缓缓归矣。",
        "两颗星星之间的距离有多远呢？",
    ]
    data = list(shape_names.printed(sorted(set("".join(phrases)))))
    title, face, shapes = zip(*data, strict=True)
    return phrases, q.Camera(
        shape_names.Alphabet.make(title, np.array(face), np.stack(shapes)), "cpu"
    )


def test_stride_and_crop():
    phrases, eye = synthetic()
    passed = total = exact = 0
    for sentence in phrases:
        for face in (False, True):
            for damage in (0, 1, 5, 14, 24):
                page = ink.snapshot(sentence, serif=face, damage=damage)
                result = eye.read(page)
                text = "".join(c.name or "_" for c in result.cells)
                assert result.accepts and isinstance(result.stream(page), Folio)
                assert len(text) == len(sentence)
                passed += sum(x == y for x, y in zip(text, sentence))
                total += len(sentence)
                exact += int(text == sentence)
    print("camera", passed, total, exact)
    assert passed >= total * 0.95


def test_blank_and_no_han():
    _, eye = synthetic()
    assert not eye.read(Image.new("RGB", (290, 76), "white")).accepts
    assert not eye.read(ink.snapshot("Multiple lines of text.")).accepts
    assert not eye.read(ink.snapshot("水")).accepts
    assert not eye.read(ink.snapshot("河流")).accepts
    assert not q.Line(0.0, ()).accepts


def test_open_rank_does_not_change_the_folio():
    words, eye = synthetic()
    page = ink.snapshot(words[0])
    seen = eye.read(page)
    before = seen.stream(page).fingerprint
    assert seen.accepts

    class Fixed:
        class palette:
            ids = {words[0][0]: 1}
            han = [1]

        @staticmethod
        def unexpected(x, faces):
            return {
                k: [[3.0] * len(x[0])]
                for k in ("markov", "unigram", "meaning", "permutation")
            }

    result = q.choose(seen, Fixed())
    assert result["uniform"]["site"] == seen.positions[0]
    assert abs(max(result["meaning"]["scores"]) - 3 - math.log(q.BASIC - 1)) < 1.0e-5
    assert seen.stream(page).fingerprint == before
