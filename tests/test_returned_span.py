from hashlib import sha256
from itertools import product
import pytest
import torch
from safetensors.torch import save
from equisymbol.visual_dialogue import returned_span as p
from research.returned_span import fit, grade, recount, seal, replay, write


def test_substrings():
    symbols = (0, 1, 2)
    for n in range(5):
        for page in product(symbols, repeat=n):
            for m in range(1, 5):
                for answer in product(symbols, repeat=m):
                    args = page, answer, True, False
                    assert fit.labels(*args) == fit.verify(*args)
    assert fit.labels((0, 1, 2), (0, 2), True, True) == (False, True)
    assert fit.labels((0, 1, 2), (0, 0), True, True) == (False, False)
    assert fit.labels((0, 1, 2), (1, 2), False, True) == (False, False)
    assert fit.labels(None, (7,), True, True) == (True, True)
    assert fit.labels(None, (7,), True, False) == (False, False)
    with pytest.raises(ValueError):
        fit.labels(None, (), True, True)


def test_surface():
    painter = fit.surface.partner().joint.alphabet.spelling
    alpha = {}
    a = fit.render("Go!晴\n a A", painter, alpha)
    for raw, expected in (
        ("Go!", (True, True)),
        ("go!", (False, False)),
        ("晴\n a", (True, True)),
        ("晴 a", (False, True)),
        ("a  A", (False, True)),
        ("a a", (False, False)),
    ):
        target = fit.render(raw, painter, alpha)
        assert fit.labels(a, target, True, False) == expected


def test_checkpoint(tmp_path):
    path = tmp_path / "w"
    w = torch.zeros(4097)
    w[-1] = 0.51
    data = save({"ordered": w})
    path.write_bytes(data)
    pin = sha256(data).hexdigest()
    assert torch.equal(p.read("ordered", pin, file=path), w)
    with pytest.raises(ValueError):
        p.read("inventory", pin, file=path)
    path.write_bytes(data + b"\n")
    with pytest.raises(ValueError):
        p.read("ordered", pin, file=path)


def test_identity():
    keys = ["marks", "packet", "record"]
    a, b = ({k: t for k in keys} for t in ("a", "b"))
    current = b | {"gate": {"plane": True, "token": 0.5}}
    data = {
        "reading": {
            "original": {1: a},
            "plane": {1: b},
            "line": {},
            "ordered": {1: current},
        }
    }
    out = grade.controls(data)
    assert out["reading"]["inventory"][1] == a
    for f in keys:
        current[f] = "different"
        with pytest.raises(ValueError):
            grade.controls(data)
        current[f] = "b"
    assert (
        write.root("ordered", write.emit.STUDIES[0], 0).parent.name
        == write.emit.STUDIES[0]
    )
    assert seal.checked and recount.check and replay.runtime
