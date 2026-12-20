import json
from pathlib import Path
from PIL import Image
import pytest
import torch

from equisymbol.visual_dialogue import (
    __main__ as ui,
    exchange as x,
    layout as l,
    prompt,
    session,
)
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from test_visual_trace import tiny


def test_load_alter_and_export(tmp_path, monkeypatch):
    from research.printed_questions.prepare import processor

    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("Need processor")
    model = session.Model(processor(), tiny(), torch.nn.Identity().eval(), name="test")
    model.about = {"test": True}
    monkeypatch.setattr(ui.runtime, "load", lambda *a, **k: model)
    picture = tmp_path / "source.png"
    Image.new("RGB", (112, 100), "blue").save(picture)
    monkeypatch.setattr(
        l,
        "read",
        lambda net, image: l.Page.take(image, [l.Place((1, 2, 35, 32), 0, 0.89)]),
    )
    parser = ui.parser()
    folder = tmp_path / "out"
    opt = parser.parse_args(
        [
            "--page-image",
            str(picture),
            "--question",
            "請翻譯。",
            "--model",
            "untouched",
            "--replace",
            "0=-",
            "--limit",
            "3",
            "--out",
            str(folder),
        ]
    )
    ui.run(opt)
    record = json.loads((folder / "reply.json").read_bytes())
    layers = x.read("layout", folder / "page")
    assert layers.render().getpixel((2, 3)) == (255, 255, 255)
    assert layers.render().getpixel((0, 3)) == (0, 0, 255)
    assert (
        record["answer"]["visible"]
        == Carrier.receive(
            lexicon(), (folder / "answer.eqg").read_bytes()
        ).ink.fingerprint
    )
    assert (
        record["answer"]["raw"]
        == Carrier.receive(
            lexicon(), (folder / "marks.eqg").read_bytes()
        ).ink.fingerprint
    )
    original = x.read("glyphs", folder / "question/input.eqg")
    assert original.ink == l.ink.typeset("請翻譯。")
    example = parser.parse_args(
        [
            "--page-layout",
            str(folder / "page"),
            "--question-glyphs",
            str(folder / "question/input.eqg"),
            "--model",
            "untouched",
            "--limit",
            "3",
            "--out",
            str(tmp_path / "again"),
        ]
    )
    ui.run(example)
    second = json.loads((tmp_path / "again/reply.json").read_bytes())
    assert record["answer"] == second["answer"]
    assert record["question"]["image"] == second["question"]["image"]
    with pytest.raises(FileExistsError):
        ui.run(opt)


def test_tokens_and_cli_validation(tmp_path):
    ident = lexicon().alphabet.encode("Study one.")
    assert x.pieces({"vocabulary": "native", "ids": list(ident)}).text == "Study one."
    with pytest.raises(ValueError):
        x.pieces({"vocabulary": "bad", "ids": [1]})
    with pytest.raises(ValueError):
        x.edit("x=-")
    with pytest.raises(ValueError):
        x.edit("-1=bad")
    assert x.edit("30=-") == (30, None)
    with pytest.raises(ValueError):
        ui.runtime.check_files("unregistered")
    before = ui.parser().parse_args(
        [
            "--typed",
            "--question-image",
            "abc",
            "--out",
            str(tmp_path / "x"),
            "--model",
            "untouched",
        ]
    )
    with pytest.raises(ValueError):
        ui.run(before)


def test_source_header_always_visible():
    assert prompt.direct("q", "p").endswith("q")
