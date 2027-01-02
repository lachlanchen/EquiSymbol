from itertools import product
from rapidfuzz.distance import Levenshtein as lev
import pytest

from research.reading_spaces import limits as g


def strings(chars, k):
    for n in range(k + 1):
        yield from map("".join, product(chars, repeat=n))


def each(bare, choices):
    spaces = {i + 1 for i, v in enumerate(choices) if v}
    return "".join(
        (" " if j in spaces else "") + letter for j, letter in enumerate(bare)
    )


def test_lifting():
    n = 0
    for target in strings("ab ", 4):
        for bare in strings("ab", 3):
            value, witness = g.unrestricted(target, bare)
            assert g.letters(witness) == bare
            assert (
                value
                == lev.distance(target, witness)
                == lev.distance(g.letters(target), bare)
            )
            n += 1
    assert n == 1815
    assert g.unrestricted("a b c", "ac")[0] == 1
    assert g.unrestricted("  a b   ", "")[0] == 2


def test_dynamic_program_matches_every_subsequence():
    n = 0
    for bare in strings("ab", 3):
        sites = range(1, len(bare))
        for status in product(range(3), repeat=len(sites)):
            options = [(0, 1) if k == 1 else (int(k == 2),) for k in status]
            valid = [each(bare, bits) for bits in product(*options)]
            held = {j for j, k in zip(sites, status) if k == 2}
            enabled = {j for j, k in zip(sites, status) if k}
            for target in strings("ab ", 3):
                cost, witness = g.minimum(target, bare, held, enabled)
                assert witness in valid and cost == min(
                    lev.distance(target, q) for q in valid
                )
                n += 1
    assert n == 3480


def test_distinct_constraints():
    vals, _ = g.chain("a b c", "ac", {1})
    assert vals["free"] == 1 and vals["internal"] == 2
    vals, _ = g.chain("ab", "a b", set())
    assert vals["internal"] == 0 and vals["preserve"] == 1
    vals, _ = g.chain("a b", "ab", set())
    assert vals["preserve"] == 0 and vals["physical"] == 1
    vals, w = g.chain("cả ế", "cảế", {1, 2})
    assert set(vals.values()) == {0} and w[-1] == "cả ế"
    with pytest.raises(ValueError):
        g.minimum("x", "x", {0}, {0})


def test_untouched_crop_centres():
    from PIL import Image
    from io import BytesIO
    import numpy as np
    from equisymbol.letter_parts import alphabet as a

    pixels = np.zeros((14, 29), np.uint8)
    pixels[:, 12:16] = 255
    buffer = BytesIO()
    # Use a dark letter on light paper and keep the majority light.
    pixels[0:8, :] = 255
    im = Image.fromarray(pixels).convert("RGBA")
    im.save(buffer, format="PNG")
    A, B = a.IDS["A"], a.IDS["B"]
    trace = {
        "image": g.c.digest(im.tobytes()),
        "regions": [(1, 8, 28, 14)],
        "cuts": [(1, 8, 14, 14), (14, 8, 28, 14)],
        "frames": [
            {
                "decisions": [(A, 0, 1), (B, 2, 3)],
                "added": 0,
                "spaced": [A, B],
                "eligible": 1,
            }
        ],
    }
    doc = {"trail": trace, "labels": "AB"}
    assert g.get_sites(doc, buffer.getvalue()) == {1}
    trace["frames"][0]["decisions"][0] = (a.OTHER, 0, 1)
    trace["frames"][0]["spaced"][0] = a.OTHER
    trace["frames"][0]["eligible"] = 0
    doc["labels"] = "�B"
    assert g.get_sites(doc, buffer.getvalue()) == set()
