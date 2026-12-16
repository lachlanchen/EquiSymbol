"""A teacher is optional and cannot affect a detached learner update."""

from copy import deepcopy
import pytest
import torch
from equisymbol.tune import Workshop
from equisymbol.lessons import Lesson, quote_answer, concatenate, print_answer
from radial import stream_visible_reply as net, stream_written_page as page, glyph_law as law
from equisymbol.lessons import _press


@pytest.fixture(scope="module")
def fixture():
    torch.manual_seed(2955)
    cfg = net.Configuration(
        page=net.Page(channels=12, heads=2, hidden=56, depth=1, groups=24),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=64,
        distance=8,
    )
    _, buf = _press()
    head = law.Shared(torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(-1, 256))
    w = page.Writer(
        page.visual.camera(device="cpu"), net.Writer(cfg, canvas=head).eval().requires_grad_(False)
    )
    q, src = print_answer("abc").visual, print_answer("wordswords").visual
    target = concatenate("book", quote_answer(src, 0, 5), "火水")
    return w, [Lesson.make(None, q, target, source=src), Lesson.make(None, q, "hello", start=2)]


def same(a, b):
    for x, y in zip(a.writer.model.parameters(), b.writer.model.parameters(), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize(
    "settings", [{}, dict(scope="decoder", forecast=0.5, horizon=2), dict(scope="all", forecast=0.1)]
)
def test_lossless_resume(fixture, tmp_path, settings):
    parent, classes = fixture
    untouched = deepcopy(parent.model.state_dict())
    first = Workshop(parent, **settings)
    assert not first.opt.state
    log = first.step(classes)
    assert log["actions"] == 12 and log["intervals"] == 1 and log["occurrences"] == 2
    target = tmp_path / "teaching"
    sha = first.save(target)
    with pytest.raises(FileExistsError):
        first.save(target)
    bad = "0" * 64
    with pytest.raises((ValueError, RuntimeError)):
        Workshop.resume(parent, target, bad)
    second = Workshop.resume(parent, target, sha)
    same(first, second)
    assert first.step(classes) == second.step(classes)
    same(first, second)
    for key, v in parent.model.state_dict().items():
        assert torch.equal(untouched[key], v)
    p = target / "course.safetensors"
    blob = bytearray(p.read_bytes())
    blob[-1] ^= 1
    p.write_bytes(bytes(blob))
    with pytest.raises((ValueError, RuntimeError)):
        Workshop.resume(parent, target, sha)


def test_treatment(fixture):
    parent, classes = fixture
    a = Workshop(parent, scope="all")
    b = Workshop(parent, scope="all", forecast=0.5, horizon=2, mode="detached")
    c = Workshop(parent, scope="all", forecast=0.5, horizon=2)
    first = a.step(classes)
    second = b.step(classes)
    third = c.step(classes)
    assert first["nats"] == second["nats"] == third["nats"]
    assert second["forecast_sites"] == third["forecast_sites"] == 8
    same(a, b)
    assert any(
        not torch.equal(x, y)
        for x, y in zip(a.writer.model.parameters(), c.writer.model.parameters(), strict=True)
    )


def test_empty_resume_and_unsupported_options(fixture, tmp_path):
    parent, classes = fixture
    with pytest.raises(ValueError):
        Workshop(parent, forecast=0.1)
    w = Workshop(parent)
    pin = w.save(tmp_path / "init")
    r = Workshop.resume(parent, tmp_path / "init", pin)
    same(w, r)
    assert not r.opt.state
    original = deepcopy(parent)
    with torch.no_grad():
        original.model.paint.bank[0, 0] ^= 1
    with pytest.raises(ValueError):
        Workshop.resume(original, tmp_path / "init", pin)
