"""Exercise the same picture boundaries through the course file as through the Python API."""

from hashlib import sha256
import json
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from equisymbol import teach
from equisymbol.lessons import _press
from equisymbol.pipeline import Pipeline
from radial import stream_visible_reply as net, stream_written_page as page, glyph_law as law


@pytest.fixture(scope="module")
def reader():
    return Pipeline()


def test_mixed_input_and_copy(tmp_path, reader):
    im = Image.new("RGB", (31, 27), "white")
    for i in range(11):
        im.putpixel((i + 1, i + 4), (0, 0, 0))
    im.save(tmp_path / "sign.png")
    mark = {"mark": "sign.png"}
    rec = {
        "question": ["A", mark, "月"],
        "source": [mark, "火", mark],
        "answer": [mark, {"copy": [0, 1]}, "月", {"copy_question": [1, 3]}],
        "start": 1,
    }
    example = teach.lesson(reader, rec, tmp_path)
    assert example.answer.events == (1, 1, "stamp", 2)
    g = example.answer.visual.cells
    assert g[0] == g[1] == g[3] and g[0].original().size == im.size
    assert len(example.page.cells) >= 6 and example.start == 1
    history = tmp_path / "before"
    history.mkdir()
    for fname, raw in example.answer.files().items():
        (history / fname).write_bytes(raw)
    again = teach.lesson(reader, {**rec, "answer": {"history": "before"}}, tmp_path)
    assert example == again


def test_validation(tmp_path, reader):
    row = dict(question="水", answer="")
    assert teach.lesson(reader, row, tmp_path).answer.events == ()
    for bad in (
        {"copy": [0, 1]},
        {"copy_question": [0, 2]},
        {"history": str(tmp_path)},
        {"mark": "../other.png"},
        12,
        [],
        {"text": "a", "copy": [0, 2]},
    ):
        with pytest.raises((OSError, ValueError)):
            teach.lesson(reader, {**row, "answer": bad}, tmp_path)
    with pytest.raises(ValueError):
        teach.lesson(reader, {**row, "optional": True}, tmp_path)
    data = tmp_path / "case.jsonl"
    data.write_text('{"question":"Q","answer":"a","answer":"b"}')
    with pytest.raises(ValueError, match="Duplicate"):
        list(teach._course(reader, data))
    data.write_text("\n" + json.dumps(row))
    assert len(list(teach._course(reader, data))) == 1


def test_real_optimizer_from_cli(tmp_path, reader, monkeypatch, capsys):
    torch.manual_seed(134)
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
    head = law.Shared(torch.frombuffer(bytearray(_press()[1]), dtype=torch.uint8).reshape(-1, 256))
    w = page.Writer(
        page.visual.camera(device="cpu"), net.Writer(cfg, canvas=head).eval().requires_grad_(False)
    )
    monkeypatch.setattr(
        teach,
        "load",
        lambda *a, **k: SimpleNamespace(prepare=reader.prepare, writer=SimpleNamespace(writer=w)),
    )
    data = tmp_path / "more.jsonl"
    rows = [
        dict(question="Why", answer="yes"),
        dict(question="请", source="日月日", answer={"copy": [0, 1]}),
        dict(question="A", answer="gloss", start=3),
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def run(name, *options):
        folder = tmp_path / name
        teach.main(
            [
                str(data),
                "--weights",
                "fixture",
                "--sha256",
                "pin",
                "--batch",
                "2",
                "--output",
                str(folder),
                *options,
            ]
        )
        rec = json.loads(capsys.readouterr().out)
        meta = (folder / "manifest.json").read_bytes()
        assert sha256(meta).hexdigest() == rec["manifest_sha256"]
        assert rec["writer_sha256"] == sha256((folder / "writer.safetensors").read_bytes()).hexdigest()
        assert len((folder / "updates.jsonl").read_text().splitlines()) == rec["epochs"] * 2
        return rec

    opts = ("--scope", "decoder", "--forecast", "0.5", "--horizon", "1")
    once = run("first", *opts)
    with pytest.raises(FileExistsError):
        run("first")
    resumed = run(
        "later", "--resume", str(tmp_path / "first"), "--manifest-sha256", once["manifest_sha256"]
    )
    direct = run("whole", *opts, "--epochs", "2")
    assert resumed["updates"] == 4 and resumed["actions"] == 18
    assert resumed["visible"] == direct["visible"] == once["visible"]
    assert resumed["writer_sha256"] == direct["writer_sha256"] != once["writer_sha256"]
