from itertools import product
import pytest
from radial.stream_folio import Folio, Glyph
from radial.ilm.ink_margin import certificate


def mark(v):
    return Glyph(1, 1, bytes([v, 0, 0, 255]))


def test_all_boxes_and_invisible_address_changes():
    a = mark(0)
    b = mark(1)
    shapes = ((a, b, b), (a, b, a), (a, a, a), (a, b, mark(2)))
    scores = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x <= y]
    fixed = exact = 0
    for shapes0, bounds in product(shapes, product(scores, repeat=3)):
        page = Folio(shapes0)
        lo, hi = zip(*bounds, strict=True)
        check = certificate(page, lo, hi)
        candidates = {
            max(range(3), key=row.__getitem__) for row in product(*(range(x, y + 1) for x, y in bounds))
        }
        images = {page.cells[i] for i in candidates}
        assert check.position in candidates
        assert check.fixed_address == (len(candidates) == 1)
        assert check.fixed_ink == (len(images) == 1)
        fixed += check.fixed_ink
        exact += check.fixed_address
        for index in (check.rival, check.different):
            if index is None:
                continue
            out = list(lo)
            out[index] = hi[index]
            assert max(range(3), key=out.__getitem__) == index != check.position
        if check.different is not None:
            assert page.cells[check.different] != page.cells[check.position]
    assert fixed > exact > 0


def test_endpoints_and_rejection():
    page = Folio((mark(1), mark(0)))
    huge = 10**400
    assert certificate(page, [huge, 0], [huge, huge]).fixed_ink
    assert not certificate(page, [0, huge], [huge, huge]).fixed_ink
    for lo, hi in (
        ([0], [0]),
        ([False, 0], [1, 1]),
        ([1, 1], [0, 0]),
        ([0, 1], [float("nan"), 2]),
        ([0, 1], [1, float("inf")]),
    ):
        with pytest.raises(ValueError):
            certificate(page, lo, hi)
