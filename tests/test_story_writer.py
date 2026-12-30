"""A local attribution can change its origin when a repeated mark disambiguates."""

from dataclasses import asdict
import pytest
import torch
from radial.stream_folio import Glyph
from equisymbol.story_writer import Reading
from research.continuing_ink import seal, render


def draw(k):
    return Glyph(1, 1, bytes((k, 0, 12, 255)))


def witness():
    a, b = draw(100), draw(200)
    codes, ids = seal.puzzle([a], (a,), (a, b))
    assert ids == [1, 0, 1, 2]
    # Report the first a in the question by a local majority. Continue
    # from the second a in the page to print the new shape b.
    page = Reading(
        None,
        None,
        torch.tensor([ids]),
        torch.zeros(1, 4, 494),
        tuple(codes),
        (draw(201), None, draw(202), draw(203)),
        frozenset([3]),
        2,
    )
    choices = [
        [1, 1, 0, 0.8, 0.36, 0.06, 0.6, 1.0],
        [2, 2, 3, 0.9, 0.7, 0.0, 0.9, 1.0],
        [0, 0, -1, 0.4, 0.4, 0.4, 0.1, 1.0],
    ]
    return page, choices


def test_crossing_from_an_alternative_origin():
    page, rows = witness()
    r = page.interpret(rows)
    assert r.crossings == (1,) and r.stop == "eos" and r.surface.cells[1] == draw(200)
    assert r.evidence.cells == (draw(201), draw(203))

    def check(conditions="continue", raw=page.raw, boundaries=(3,)):
        return seal.decode(
            page.bank,
            page.x[0].tolist(),
            raw,
            boundaries,
            page.size,
            dict(**asdict(r), seconds=0),
            conditions,
            r.surface.cells,
            r.evidence.cells,
        )

    counts = check()
    assert counts["crossed"] == counts["successor"] == counts["unseen"] == 1
    with pytest.raises(AssertionError):
        check("off")
    with pytest.raises(AssertionError):
        check(boundaries=())
    with pytest.raises(AssertionError):
        check(raw=(*page.raw[:3], draw(7)))


def test_reject_crossing_the_question_end():
    page, rows = witness()
    rows[1][2] = 2
    with pytest.raises(ArithmeticError):
        page.interpret(rows)


def test_stop_empty_and_cap():
    page, rows = witness()
    assert page.interpret([rows[-1]]).surface is None
    with pytest.raises(ArithmeticError):
        page.interpret(rows[:2])
    r = page.interpret([rows[0]] * 193)
    assert len(r.surface) == 192 and len(r.trace) == 193 and r.stop == "cap"


def test_donor_keeps_split():
    rows = [
        dict(title=t, group=g, ordinal=i)
        for i, (t, g) in enumerate(zip("aabcz", "00011", strict=True))
    ]
    assert list(render.donors(rows)) == [2, 2, 0, 4, 3]
    with pytest.raises(ValueError):
        list(render.donors(rows[:2]))
