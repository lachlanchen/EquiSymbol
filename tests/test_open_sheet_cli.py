from hashlib import sha256
import json
import pytest

from equisymbol import read_page as cli
from equisymbol.visual_dialogue import ink
from radial.stream_folio import png

pytest_plugins = ["test_open_sheet_bands"]


def test_args(tmp_path):
    for bad in [
        [],
        ["--page", "x"],
        ["--page", "x", "--limit", "33", "--text", "z"],
        ["--long", "--visual", "--text", "?"],
    ]:
        with pytest.raises(SystemExit):
            cli.arguments(bad + ["--out", str(tmp_path / "x")])


def test_repeated(example, tmp_path):
    model, image = example
    path = tmp_path / "p.png"
    path.write_bytes(png(image))
    output = tmp_path / "first"
    args = cli.arguments(
        [
            "--page",
            str(path),
            "--text",
            "A?",
            "--text",
            "B?",
            "--image",
            str(path),
            "--text",
            "A?",
            "--out",
            str(output),
        ]
    )
    report = cli.run(model, args)
    assert report["storage"]["bytes"] > 0
    assert [x["channel"] for x in report["questions"]] == [
        "short",
        "short",
        "visual",
        "short",
    ]
    assert report["questions"][0]["marks"] == report["questions"][3]["marks"]
    assert report["source"]["rgb"] == ink.visual_hash(
        cli.source(output / "source").picture()
    )
    assert (
        json.loads((output / "answers.json").read_text())["questions"]
        == report["questions"]
    )
    for q in report["questions"]:
        folder = output / q["folder"]
        assert not (folder / "page").exists()
        assert q["marks"] == sha256((folder / "answer.eqg").read_bytes()).hexdigest()
        assert q["record"] == sha256((folder / "reply.json").read_bytes()).hexdigest()
    args = cli.arguments(
        [
            "--page",
            str(output / "source"),
            "--glyphs",
            str(output / "0001/question/glyphs.eqg"),
            "--out",
            str(tmp_path / "two"),
        ]
    )
    one = cli.run(model, args)
    assert one["questions"][0]["marks"] == report["questions"][0]["marks"]
    with pytest.raises(FileExistsError):
        cli.run(model, args)
    record = output / "source" / "reply.json"
    doc = json.loads(record.read_bytes())
    doc["rgb"] = "changed"
    record.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="changed"):
        cli.source(output / "source")


def test_text_in_pixels(example, tmp_path):
    model, _ = example
    report = cli.run(
        model,
        cli.arguments(
            [
                "--passage",
                "some paper",
                "--text",
                "Read",
                "--visual",
                "--limit",
                "9",
                "--out",
                str(tmp_path / "r"),
            ]
        ),
    )
    assert report["questions"][0]["channel"] == "visual"
    assert cli.source(tmp_path / "r/source").spelling() == "some paper"
