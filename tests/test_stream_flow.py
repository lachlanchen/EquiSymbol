import pytest
from random import Random
from pathlib import Path
import torch
from hashlib import sha256
from safetensors.torch import save_file

from radial.stream_flow import Break, Line, Plan, FEATURES, Model, read, vectors
from research import stream_flow_material as material


def test_recover_reversible_positions():
    x = Plan("c\n\nd\n漢\n字\nR", (Break(2, 1, ()), Break(6, 2, ()), Break(8, 0, ())))
    r = x.apply()
    assert r.value == "c\n d\n漢字\nR" and r.interval(5, 7) == (5, 8)
    assert r.excluded == (6,)
    assert r.positions == (0, 1, 2, 3, 4, 5, 7, 8, 9)
    assert x.apply("join").value == "c\nd\n漢字R"
    assert x.apply("camera").value == x.source
    with pytest.raises(ValueError):
        r.interval(5, 10)
    with pytest.raises(ValueError):
        Plan("x", (Break(0, 2, ()),)).apply()


def test_only_separator(tmp_path: Path):
    raw = "z\n甲\n字"
    cells = [
        ((0, 0, 9, 10), "ink"),
        ((10, 0, 19, 10), "ink"),
        ((20, 0, 28, 10), "ink"),
        (None, "layout"),
        ((0, 20, 10, 30), "ink"),
    ]
    file = tmp_path / "boundary.safetensors"
    save_file(Model().state_dict(), file)
    digest = sha256(file.read_bytes()).hexdigest()
    m = Model.load(digest, tmp_path)
    assert not m.training and not next(m.parameters()).requires_grad
    with pytest.raises(ValueError):
        Model.load("0" * 64, tmp_path)
    result = read(m, raw, cells)
    assert result.apply("join").value == "z\n甲字"
    assert result.apply("space", values="a\nb$c").value == "a\nb c"
    assert len(result.breaks) == 1 and sum(result.breaks[0].distribution) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        read(m, raw, cells[:-1])


def test_wrap_is_lossless():
    rng = Random(8470)
    for _ in range(200):
        s = material.canonical("".join(rng.choices("aBa字¿! 蔡\tw\nw ", k=254)))
        for w in (False, True):
            run = list(material.wrap(s, [rng.uniform(0.1, 1.1) for _ in s], rng.uniform(5, 27), w))
            assert "".join(x + c for x, c, _ in run) == s
            assert all(q and q == q.strip() for q, _, _ in run)
        v, y = material.teach(s, 75)
        assert len(v) == len(y)
        assert torch.tensor(v).isfinite().all()


def test_scale_translation():
    rows = [Line("Hieroglyphs are", (3, 2, 98, 22)), Line("beautiful", (4, 24, 64, 44))]
    features = vectors(rows)
    assert len(features[0]) == FEATURES
    assert features == vectors([Line(r.raw, tuple(4 * t - 3 for t in r.box)) for r in rows])
