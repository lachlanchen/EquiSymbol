from hashlib import sha256
import json
import pytest
from radial.ilm.train import Course, run, parser
from radial.ilm.language import Model, Input
from radial.ilm.context import Context


def save(file, rows):
    file.write_bytes(b"".join(json.dumps(a, ensure_ascii=False).encode() + b"\n" for a in rows))


def launch(file, folder, *rest):
    opts = parser().parse_args(
        [
            str(file),
            "--output",
            str(folder),
            "--batch",
            "2",
            "--epochs",
            "2",
            "--every",
            "2",
            "--press",
            "trained",
            *rest,
        ]
    )
    return run(opts)


def pin(folder):
    return sha256((folder / "status.json").read_bytes()).hexdigest()


def examples(root):
    infile = root / "data.jsonl"
    page = Input("trained").stream("年九月").visual
    (root / "page.png").write_bytes(page.framed())
    rows = [
        dict(id="one", question="when?", source={"frame": "page.png"}, spans=[[1, 3]]),
        dict(id="two", source="sunset"),
        dict(id="three", question="yes", source={"tokens": [10941, 441]}, spans=[[0, 6]]),
        dict(
            id="four",
            question="where",
            source="ink",
            other={"source": "i-nk"},
            ends=[[1, 2], [2, 3], [3, 4]],
        ),
        dict(id="five", source=["春", {"glyph": "page.png"}]),
    ]
    save(infile, rows)
    return infile, rows


def test_resume_and_continuation(tmp_path, monkeypatch):
    f, rows = examples(tmp_path)
    a, b, c = [tmp_path / name for name in ("reference", "paused", "continued")]
    first = launch(f, a)
    assert first["complete"] and first["step"] == 6 and first["summary"]["answers"] == 4
    with pytest.raises(FileExistsError):
        launch(f, a)
    pending = launch(f, b, "--until", "3")
    assert pending["step"] == 3 and not pending["complete"] and pending["weights"] is None
    resume = pin(b)
    with pytest.raises(ValueError):
        launch(f, b, "--resume", "0" * 64)
    with pytest.raises(ValueError):
        launch(f, b, "--resume", resume, "--seed", "7")
    with monkeypatch.context() as patch:
        patch.setattr("radial.ilm.train.implementation", lambda: {})
        with pytest.raises(ValueError, match="Changed course"):
            launch(f, b, "--resume", resume)
    save(f, rows[::-1])
    with pytest.raises(ValueError):
        launch(f, b, "--resume", resume)
    save(f, rows)
    last = launch(f, b, "--resume", resume)
    assert not list(b.glob("*.pt")) and last["complete"]
    for key in ("weights", "last", "summary", "config"):
        assert first[key] == last[key]
    weights = b / "reader.safetensors"
    ctx = Context.load(weights, last["weights"])
    assert ctx.predict("q", "abc", [2]).positions == (2,)
    assert Model.load(weights, last["weights"]).read("q", "x").projection.text == "x"
    save(f, rows[:1])
    again = launch(f, c, "--coefficient", "0", "--weights", str(weights), "--sha256", last["weights"])
    assert last["weights"] != again["weights"] and again["config"]["initial"] == last["weights"]
    assert not again["summary"]["hidden"] and not list(c.glob("*.pt"))


def test_changed_images(tmp_path):
    f, rows = examples(tmp_path)
    data = Course(f, "shape")
    (tmp_path / "page.png").write_bytes(Input().stream("wood").visual.framed())
    with pytest.raises(ValueError, match="pictures changed"):
        data.get(0)
    save(f, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="record changed"):
        data.get(1)
    with pytest.raises(ValueError, match="Duplicate"):
        Course(f, "shape")
    save(f, rows)
    with pytest.raises(ValueError, match="labelled"):
        Course(f, "shape", supervised=True)
