# ruff: noqa: F811
from contextlib import contextmanager
import functools
import json

import pytest
from equisymbol import train_sightline as cli
from equisymbol.visual_dialogue import network
from test_shared_reader import loaded  # noqa:F401
from test_visual_lessons import single_block
from test_visual_lessons_train import collection


def test_commands(tmp_path):
    assert cli.arguments(["serve", "mine", "--port", "0"]).request.port == 0
    assert cli.arguments(["check", "x"]).collection.name == "x"
    for bad in (
        ["read", "folder", "--serve"],
        ["serve", "mine", "--drawings"],
        ["fit", "x", str(tmp_path)],
        ["fit", "x", str(tmp_path), "--resume"],
    ):
        with pytest.raises(SystemExit):
            cli.arguments(bad)


def test_full_cli(tmp_path, loaded, monkeypatch, capsys):
    single_block(monkeypatch)
    monkeypatch.setattr(
        network, "Update", functools.partial(network.Update, blocks=1, rank=7)
    )
    loaded.net.eval().requires_grad_(False)
    loaded.about["revision"] = "example"
    source = collection(tmp_path)
    opens = []

    @contextmanager
    def fake(device, folder):
        opens.append((device, folder))
        yield loaded

    monkeypatch.setattr(cli.sightline, "opened", fake)

    def run(*argv):
        cli.main(list(map(str, argv)))
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    check = run("check", source.path)
    assert check["identity"] == source.identity and not opens
    model = tmp_path / "learned"
    common = ["fit", source.path, model, "--device", "cpu", "--batch", 2]
    first = run(*common, "--pause", 1)
    final = run(*common, "--resume")
    assert first["status"] == "paused" and final["restored"] == first["checkpoint"]
    path = tmp_path / "reply"
    r = run(
        "read",
        model,
        "--device",
        "cpu",
        "--photo",
        "--page-text",
        "Lime",
        "--text",
        "Ink?",
        "--sight",
        "--limit",
        2,
        "--out",
        path,
    )
    assert r["model"]["adapter_sha256"] == final["weights"]
    assert r["glyphs"] == str(path / "answer.eqg") and (path / "answer.eqg").is_file()
    assert opens == [("cpu", None)] * 3
