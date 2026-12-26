"""Small exhaustive physical checks for the geometric bound."""

from itertools import product
import math

from PIL import Image
import numpy as np
import pytest
from equisymbol.visual_dialogue import page_budget as b
from equisymbol import language


def possible(gaps, retained, tick):
    return all(
        0 <= n <= z - a and (n == z - a or n * tick >= 128 * t)
        for n, (a, z, t) in zip(retained, gaps, strict=True)
    )


def test_shortest():
    trials = 0
    for v in product([0, 1], repeat=7):
        x = b.Axis.from_ink(v, False)
        lengths = [q - p for p, q, _ in x.gaps]
        cost = x.spans()
        for k in [1, 73, 127, 240, 342, 511, 512]:
            ok = [
                row
                for row in product(*(range(d + 1) for d in lengths))
                if possible(x.gaps, row, k)
            ]
            target = min(map(sum, ok))
            assert sum(sum(row) == target for row in ok) == 1
            assert cost[k - 1] == target + sum(v) == len(x.places(k))
            trials += 1
    assert trials == 896


def test_all_integer_windows():
    # Exhaustive possible gaps and budgets on two axes, allowing internal
    # and edge clearances. A continuous relaxation would miss jumps.
    for x, y in [
        (b.Axis(92, ((8, 19, 8), (71, 77, 8))), b.Axis(108, ((0, 12, 16),))),
        (b.Axis(75, ((70, 75, 16),)), b.Axis(77, ((13, 22, 8), (27, 38, 8)))),
    ]:

        def exact(d, k):
            ranges = [range(z - a + 1) for a, z, _ in d.gaps]
            active = d.size - sum(z - a for a, z, _ in d.gaps)
            return min(
                math.ceil((active + sum(u)) * k / 4096)
                for u in product(*ranges)
                if possible(d.gaps, u, k)
            )

        for tick in [127, 194, 279, 318, 342, 511]:
            u = x.spans()[tick - 1]
            v = y.spans()[tick - 1]
            assert math.ceil(u * tick / 4096) * math.ceil(v * tick / 4096) == exact(
                x, tick
            ) * exact(y, tick)


def test_nonmonotonic():
    axis = b.Axis(320, ((0, 96, 8), (97, 193, 8), (194, 290, 8)))
    n = axis.spans()
    assert [math.ceil(k * n[k - 1] / 4096) for k in (31, 32)] == [2, 1]


@pytest.mark.parametrize("budget", [896, 1280, 2560])
@pytest.mark.parametrize("margins_only", [False, True])
def test_inverse_actual_grid_and_untouched_pixels(budget, margins_only):
    page = np.full((1472, 1702, 3), 255, np.uint8)
    page[141:1270:81, 195:1500:35] = (200, 12, 43)
    page[1307, 1070] = [254, 255, 255]
    im = Image.fromarray(page)
    fitted, p, r = b.project(im, budget, margins_only=margins_only)
    assert r["achieved"] >= r["original"] and r["ceiling"] >= min(512, r["achieved"])
    assert (
        r["tick"] > r["original"]
        and fitted.width < im.width
        and fitted.height < im.height
    )
    assert r["grid"] == b.reading_field.grid(fitted.size, budget)
    assert p.recover(fitted).tobytes() == im.tobytes()
    assert (np.array(fitted) != 255).sum() == (page != 255).sum()
    fitted.putpixel((0, 0), (12, 16, 99))
    with pytest.raises(ValueError):
        p.recover(fitted)


def test_blank_marks():
    im = Image.new("RGB", (159, 70), "white")
    out, m, r = b.project(im)
    assert r["tick"] == 0 and r["ceiling"] is None
    assert m.recover(out) == im
    with pytest.raises(ValueError):
        language.see("one").fit()
    with pytest.raises(ValueError):
        b.project(im, 512)
    with pytest.raises(ValueError):
        b.project(im.convert("L"))
