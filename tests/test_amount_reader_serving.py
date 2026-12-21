"""Occurrence identity, blank paths, closed coefficients and open witnesses."""

import json
from PIL import Image
import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from equisymbol import read_amounts as cli
from equisymbol.visual_dialogue import receipts as r, amount_lens as m, reading


def page():
    y, x = np.mgrid[0:96, 0:80]
    return Image.fromarray(np.stack((x, y, x + y), axis=-1).astype(np.uint8))


def proposal():
    # Site one and two show the same number, with distinct ink.
    data = np.zeros((m.SITES, 44), np.float32)
    data[0, :4] = [0.25, 0, 0.5, 0.25]
    data[1, :4] = [0.25, 0.25, 0.5, 0.5]
    data[2, :4] = [0, 0, 0.25, 0.25]
    data[:2, 4:11] = [6, 6, 0, 6, 11, 1, 0]
    scores = np.zeros((m.D, m.SITES + 1), np.float32)
    scores[2, 1:3] = [10, 9]
    scores[3, 1] = 8
    scores[4, 3] = 7
    return np.concatenate((scores.ravel(), data.ravel()))


def test_allocations(tmp_path):
    image = page()
    p = r.Printer()
    x = proposal()
    independent = p.form(image, x, False)
    assert [f["site"] for f in independent.fields] == [0, 0, 1, 1, 3]
    joint = p.form(image, x, True)
    assert [f["site"] for f in joint.fields] == [0, 0, 2, 1, 3]
    assert [f["value"] for f in joint.fields] == ["?", "?", "55.0", "55.0", None]
    assert joint.fields[4]["status"] == "incomplete"
    assert independent.packets["total.eqg"] == joint.packets["total.eqg"]
    assert independent.packets["total-source.eqg"] != joint.packets["total-source.eqg"]
    assert joint.packets["cash-source.eqg"] != joint.packets["total-source.eqg"]
    model = r.Reader(None, p, "joint", 0, {})
    result = cli.export(image, joint, model, tmp_path / "receipt")
    assert json.loads((tmp_path / "receipt/reply.json").read_text()) == result
    retained = tmp_path / "receipt/total-source.png"
    assert Image.open(retained).tobytes() == image.crop((20, 24, 40, 48)).tobytes()
    assert reading.opaque(
        (tmp_path / "receipt/cash.eqg").read_bytes()
    ) == reading.spelled("55.0")
    assert (tmp_path / "receipt/change-source.eqg").exists()
    assert not (tmp_path / "receipt/change.eqg").exists()
    with pytest.raises(FileExistsError):
        cli.export(image, joint, model, tmp_path / "receipt")


def test_invalid():
    data = proposal()
    data[-1] = 1.5
    with pytest.raises(ValueError):
        r.unpack(data)
    data[-1] = np.nan
    with pytest.raises(ValueError):
        r.unpack(data)
    with pytest.raises(ValueError):
        r.weights("joint-random")


def test_ordinary_cli(tmp_path, capsys):
    image = page()
    image.save(tmp_path / "image.png")
    torch.manual_seed(32)
    source = r.Machine()
    for key, net in zip(
        r.weights("joint"), (source.detector, source.pen, source.allocate), strict=True
    ):
        save_file(net.state_dict(), tmp_path / (key + ".safetensors"))
    cli.main(
        [
            str(tmp_path / "image.png"),
            "--folder",
            str(tmp_path),
            "--out",
            str(tmp_path / "one"),
        ]
    )
    stdout = json.loads(capsys.readouterr().out)
    summary = json.loads((tmp_path / "one/reply.json").read_text())
    assert len(stdout) == 5 and stdout == summary["fields"]
    assert len(summary["paths"]) == 24 and len(summary["scores"]) == 5
    restored = r.Reader.load(tmp_path, expected=summary["weights"])
    second = restored.read((tmp_path / "image.png").read_bytes())
    assert second.fields == stdout
    assert second.as_dict()["packets"] == summary["packets"]
    with pytest.raises(ValueError, match="detector"):
        r.Reader.load(tmp_path, expected=summary["weights"] | {"detector": "wrong"})
