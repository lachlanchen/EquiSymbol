import pytest
from PIL import Image
import torch
from radial.ilm.language import Input
from radial.ilm.paired_learning import Address, Example, Region, prepare, optimizer, step
from radial.ilm.paper import Layout
from radial.ilm.relation import Relation
from hashlib import sha256


def test_groups():
    press = Input("trained")
    s = press.stream("abc", "ddd", "efg")
    p, q = prepare(s, [Example("What?", Address(4, 2), None), Example("?", "absent", "absent")])
    assert p.labels.tolist() == [[129, -1], [-2, -2]] and all(a is None and b is None for a, b in q)
    loaded = p.load()
    with pytest.raises(ValueError, match="at least one observed"):
        m = Relation()
        actual = prepare(s, [Example("x")])[0].load()
        step(m, optimizer(m), actual, 1, 2)
    assert torch.equal(loaded.take([1, 0]).labels, loaded.labels.flip(1))
    with pytest.raises(ValueError):
        prepare(s, [Example("x", Address(1, 3))])
    with pytest.raises(ValueError):
        prepare(s, [Example("x", Region((0, 1, 2, 3)))])
    with pytest.raises(ValueError):
        prepare(s, [Example("x", 123)])
    with pytest.raises(ValueError):
        prepare(s, [])


def test_training_photograph():
    x = Image.new("RGBA", (48, 16), "white")
    x.paste("black", (3, 3, 7, 7))
    x.paste("grey", (24, 0, 30, 16))
    b = tuple((j, 0, j + 16, 16) for j in range(0, 48, 16))
    field = Layout(x, x.size, False, 0, ((b, b),), sha256(x.tobytes()).hexdigest()).stream()
    p, q = prepare(
        field,
        [
            Example("Read the two marks", Region((0, 1, 33, 13)), None),
            Example("marker", Region((2, 0, 15, 16)), Region((45, 10, 46, 11))),
            Example("No mark", "absent", "absent"),
        ],
    )
    assert q[0][0].hit and not q[1][1].hit
    assert p.labels.tolist() == [[1, -1], [0, -1], [-2, -2]]
    m = Relation()
    opt = optimizer(m)
    example = p.load()
    before = m.code.weight.detach().clone()
    for i in range(2):
        values = step(m, opt, example, i + 1, 2, together=bool(i))
        assert values.shape == (10,) and values.isfinite().all()
        assert values[[3, 5, 7, 9]].tolist() == [2, 0, 2, 1]
    assert not torch.equal(m.code.weight, before)
    with pytest.raises(ValueError):
        step(m, opt, example, 0, 1)
