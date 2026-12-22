import itertools
import numpy as np
import pytest
from PIL import Image
from research.bilingual_evidence import seal, frame, match


def test_draws_match_every_tied_triple():
    rule = match.ranking
    for x in itertools.product((-1.0, 0.25, 1.0), repeat=3):
        values = rule.integers(x)
        for y in itertools.product((1, 2, 3), repeat=3):
            assert seal.draw(x, y) == rule.first(rule.masses(values, y))


def test_crop_original_and_replacement():
    x = Image.new("RGB", (50, 29), (25, 80, 112))
    x.putpixel((20, 19), (255, 0, 180))
    item = frame.Prints(x).take([4, 2, 47, 28])
    seal.verify_crop(np.asarray(x), item, {})
    x.putpixel((20, 19), (255, 0, 181))
    with pytest.raises(ValueError):
        seal.verify_crop(np.asarray(x), item, {})
    with pytest.raises(AssertionError):
        seal.check_placement(x.size, x.size, item, (5, 2, 47, 28))


def test_unseen_evidence_is_blocked():
    with pytest.raises(ValueError):
        seal.closed("")
