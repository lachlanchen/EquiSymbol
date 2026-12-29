from collections import Counter
from math import isclose

from PIL import ImageChops
import torch
import numpy as np
import pytest

from equisymbol.document_eye.history import Focus
from equisymbol.visual_dialogue import ink
from research.book_history import lessons as training, train
from research.point_and_read.render import printed


def test_both_sides():
    b, course = training.plan({"字", "水"})
    assert "字" not in b and "水" not in b
    for r, s in zip(course["single"], course["pair"], strict=True):
        for key in ("twin", "head", "serif", "width", "language", "damage"):
            assert r[key] == s[key]
    for i in range(0, len(course["pair"]), 2):
        a, b = course["pair"][i : i + 2]
        assert a["head"] != b["head"]
        x, y = (r["frame"].replace("○", r["head"]) for r in (a, b))
        assert x != y and Counter(x) == Counter(y)
        assert x.find(a["head"]) >= 0 and b["head"] in x
        assert a["twin"] == b["twin"]
    for row in [course["single"][15], course["common"][55], *course["pair"][:4]]:
        text, clean, _ = printed(row["frame"], row["head"], row["serif"], row["width"])
        assertion = ink.compose(ink.typeset(text, row["serif"]), row["width"])
        assert (
            clean.size == assertion.size
            and not ImageChops.difference(clean, assertion).getbbox()
        )
        word, size, screen, uv = training.expose(row)
        assert text == word and np.isfinite(uv).all() and screen.shape == (32, 2048)


def test_minibatch():
    torch.set_num_threads(1)
    torch.manual_seed(251)
    m = Focus()
    screen = torch.randint(0, 255, (3, 32, 2048), dtype=torch.uint8)
    target = torch.tensor([[900.0, 16.0], [12.0, 12.0], [1567.0, 17.0]])
    loss = train.focus_loss(m(screen), target)
    loss.backward()
    assert torch.all(m.direction.out.weight == 0)
    assert m.direction.out.weight.grad.norm() > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    assert isclose(train.rate(64), 0.0008)
    assert isclose(train.rate(1536), 0.00008)
    with pytest.raises(ValueError):
        train.rate(0)
