"""The pair order, physical cuts and source binding are independent."""

from fractions import Fraction
from itertools import combinations
from io import BytesIO
import numpy as np
from PIL import Image
import pytest

from equisymbol.document_eye import library, pages, spread as s


def unit(*cols):
    a = np.zeros(s.embedding.WIDTH, dtype="f")
    a[: len(cols)] = cols
    return a / np.linalg.norm(a)


def frames(*rows):
    return s.routes.Frames(tuple(f"{i:064x}" for i in range(len(rows))), np.stack(rows))


def test_screening():
    random = np.random.default_rng(1209)
    for w in (2, 7, 24, s.embedding.WIDTH):
        for n in (3, 8, 13):
            book = frames(*(unit(*random.normal(size=w)) for i in range(n)))
            search = s.Search(book)
            for i in range(5):
                q = unit(*random.normal(size=w))
                score = {}
                q0 = np.rint(q.astype("d") * s.K).astype(np.int64)
                for a, b in combinations(range(n), 2):
                    ab = (
                        np.rint(book.vectors[[a, b]].astype("d") * s.K)
                        .astype(np.int64)
                        .sum(axis=0)
                    )
                    x, y = int(q0 @ ab), int(ab @ ab)
                    if y:
                        score[a + 1, b + 1] = Fraction(x * abs(x), y)
                chosen = search.best(q)
                best = max(score.values())
                assert chosen.sheets == max(score, key=score.get)
                assert Fraction(chosen.signed_square, chosen.norm) == best
                assert chosen.ties == list(score.values()).count(best)
                assert chosen.shortlist == sum(
                    v // 1 == best // 1 for v in score.values()
                )


def test_different_pages_and_pairs():
    q = unit(1)
    group = frames(unit(3, 2), unit(3, 2), unit(3, -2))
    assert s.pair_of_ranks(group, q) == (1, 2)
    best = s.Search(group).best(q)
    assert best.sheets == (1, 3) and best.ties == 2
    assert s.Search(group).best(-q).sheets == (1, 2)
    assert s.Search(frames(q, -q, q)).best(q).degenerate == 2
    with pytest.raises(ValueError):
        s.Search(frames(q, -q)).best(q)
    with pytest.raises(ValueError):
        s.Search(frames(q))
    with pytest.raises(ValueError):
        s.Search(group).best(np.zeros_like(q))


@pytest.mark.parametrize(
    "a,b", [((32, 40), (32, 40)), ((50, 10), (60, 20)), ((45, 45), (45, 45))]
)
def test_no_changed_pixels(a, b):
    left, right = Image.new("RGB", a, "orange"), Image.new("RGB", b, "gray")
    im, cuts = s.compose(left, right)
    assert im.width * im.height == min(
        (a[0] + 16 + b[0]) * max(a[1], b[1]), (a[1] + 16 + b[1]) * max(a[0], b[0])
    )
    if a == b and a[0] == a[1]:
        assert cuts[1]["box"][1] == 0
    for frame, cut in zip([left, right], cuts):
        assert im.crop(tuple(cut["box"])).tobytes() == frame.tobytes()
        im.paste("white", tuple(cut["box"]))
    assert im.getextrema() == ((255, 255),) * 3


def test_pdf_source_binding():
    out = BytesIO()
    a, b, c = [
        Image.new("RGB", (136, 160), color) for color in ("blue", "red", "green")
    ]
    a.save(out, "PDF", save_all=True, append_images=[b, c])
    pdf = out.getvalue()
    imgs = [pages.identity(x) for x in library.photos(pdf)]
    book = s.routes.Frames(tuple(imgs), np.stack([unit(1)] * 3))
    im, location = s.from_pdf(pdf, [3, 1], frames=book)
    assert location["numbers"] == [1, 3] and location["rgb"] == pages.identity(im)
    assert [x["rgb"] for x in location["sheets"]] == [imgs[0], imgs[2]]
    with pytest.raises(ArithmeticError):
        s.from_pdf(pdf, [1, 3], frames=frames(unit(1), unit(1), unit(1)))
    for bad in ([1, 1], [3, 4], [0, 1], [True, 2], 1, [2], [1, 2, 3], "23"):
        with pytest.raises(ValueError):
            s.from_pdf(pdf, bad)
