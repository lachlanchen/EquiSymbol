"""Use disposable random tensors for loader, grouping and checkpoint failures."""

from hashlib import sha256
import json

import pytest
import torch
from safetensors.torch import save_file, load_file

from equisymbol import model
from equisymbol.draft import Draft, Glyph, Folio, History
from equisymbol.lessons import print_answer, quote_answer, concatenate


def _pin(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(237)
        chk = model.checkpoint
        bank = chk.read_pictures(chk.BANK, file=chk.FILES / "paint.u8")
        writer = model.small_pen.new_writer(bank)
        path = tmp_path_factory.mktemp("test-small") / "writer.safetensors"
        save_file(writer.state_dict(), path)
        return path, _pin(path)


def test_identify(fixture, tmp_path):
    path, sig = fixture
    assert model._layout(path, sig) == (path, "small")
    with pytest.raises(ValueError):
        model.Model.load(path, "e" * 64)
    p = tmp_path / "scratch"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checkpoint"):
        model._layout(p, _pin(p))

    def check(data, run=model._layout):
        save_file(data, p)
        with pytest.raises(ValueError):
            run(p, _pin(p))

    choose = torch.zeros((5, 160))
    paint = torch.zeros((2, 3))
    check({"choose.weight": choose})
    check({"paint.root.weight": paint})
    check({"paint.rows.weight": paint, "choose.weight": choose})
    check({"paint.root.weight": paint, "choose.weight": choose, "paint.rows.weight": paint.clone()})
    check({"paint.root.weight": paint, "choose.weight": choose}, model.Model.load)
    check({"paint.root.weight": paint, "choose.weight": torch.zeros(5, 30)})
    data = load_file(str(path))
    check({**data, "choose.weight": choose.double()}, model.Model.load)
    check({**data, "choose.weight": torch.full_like(choose, float("nan"))}, model.Model.load)
    check({**data, "choose.bias": torch.zeros(4)}, model.Model.load)


def inputs():
    # A literal opaque control-coloured ink cell stays an ordinary glyph here.
    novel = Glyph(1, 2, bytes([60, 64, 63, 255, 57, 24, 33, 0]))
    src = Folio((novel, novel))
    history = concatenate(quote_answer(src, 0, 1), print_answer("山河"))
    return Draft(Folio((novel,)), src, history)


def test_direct_training_and_resume(fixture, tmp_path):
    path, sig = fixture
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(112)
        before = torch.get_rng_state()
        pen = model.Model.load(path, sig)
        assert torch.equal(before, torch.get_rng_state())
    inv = pen.inventory()
    assert (inv["writer"], inv["camera"], inv["width"]) == (4107678, 908352, 160)
    assert not inv["projection_supplied"] and not inv["projection_in_feedback"]
    a = inputs()
    example = pen.lesson(a.png())
    first = pen.resume(a.png(), maximum=3, pictures_only=True)
    question = pen(a.question, source=a.source, maximum=3, history=a.history, pictures_only=True)
    assert first.visual == question.visual
    assert first.reply.trace == question.reply.trace
    assert not set(("readout", "exact")) & vars(pen.writer).keys()
    draft = Draft.from_response(first, previous=a.history)
    assert draft.through(len(a.history.events)) == a
    parent = pen.writer.writer.model
    course = pen.workshop(scope="decoder", forecast=0.5, horizon=1)
    other = tmp_path / "partial"
    cost = course.step([example])
    assert cost["actions"] == 4
    cursor = course.save(other)
    with pytest.raises(ValueError):
        pen.workshop(resume=other, manifest_sha256="b" * 64)
    with pytest.raises(ValueError):
        pen.workshop(resume=other, manifest_sha256=cursor, rate=1.0e-6)
    again = pen.workshop(resume=other, manifest_sha256=cursor)
    assert course.step([example]) == again.step([example])
    assert all(
        torch.equal(x, y)
        for x, y in zip(course.writer.model.parameters(), again.writer.model.parameters(), strict=True)
    )
    assert any(
        not torch.equal(x, y)
        for x, y in zip(parent.parameters(), course.writer.model.parameters(), strict=True)
    )
    assert _pin(path) == sig
    updated = other / "writer.safetensors"
    challenger = model.Model.load(updated, _pin(updated))
    with pytest.raises(ValueError):
        challenger.workshop(resume=other, manifest_sha256=cursor)
    assert challenger.inventory()["layout"] == "small"
    invalid = Draft(
        a.question,
        None,
        History(Folio((model.checkpoint.redraw.native.square(bytes([27]) * 256),)), ("stamp",)),
    )
    with pytest.raises(ValueError, match="outside the pen"):
        course.step([pen.lesson(invalid)])
    with pytest.raises(ValueError, match="no exact source"):
        course.step(
            [pen.lesson(Draft(a.question, None, History(Folio((Glyph(1, 1, bytes(4)),)), (1,))))]
        )


def test_command(fixture, tmp_path):
    path, sig = fixture
    args = ["--weights", str(path), "--sha256", sig]
    first = tmp_path / "one"
    a = model.run(
        args + ["--question", "山", "--source", "河", "--maximum", "3", "--output", str(first)]
    )
    assert a["writer"] == "small" and a["draft"]["available"]
    assert _pin(first / "draft.png") == a["files"]["draft.png"]
    draft = tmp_path / "input.png"
    draft.write_bytes(inputs().png())
    second = tmp_path / "two"
    b = model.run(
        args
        + [
            "--draft",
            str(draft),
            "--through",
            "2",
            "--edit",
            "0=水",
            "--maximum",
            "3",
            "--output",
            str(second),
            "--pictures-only",
        ]
    )
    assert b["prior"]["events"] == 2 and b["readback"] == "none"
    assert Draft.load((second / "draft.png").read_bytes()).source == inputs().source
    assert "index.html" in b["files"]
    with pytest.raises(FileExistsError):
        model.run(args + ["--question", "山", "--output", str(first)])
    train = tmp_path / "lessons.jsonl"
    train.write_text(json.dumps({"question": "水", "answer": "山"}) + "\n")
    result = model.run(["teach", str(train), *args, "--output", str(tmp_path / "lesson")])
    assert result["updates"] == 1 and result["actions"] == 2
