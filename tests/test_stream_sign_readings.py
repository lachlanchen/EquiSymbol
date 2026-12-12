"""Reader-side sign suggestions cannot overwrite the photographed source."""

import pytest
import torch
import numpy as np
from PIL import Image
from radial.stream_sign_readings import readings, native, export, read_signs, load_input
from radial.stream_recurrence import RecurrentSign, LocalLaw, START
from radial.stream_folio import Folio, Glyph


@pytest.fixture(scope="module")
def kit():
    j = native()
    alphabet = "子月水"
    torch.manual_seed(37)
    model = RecurrentSign(alphabet, np.array([0.35, 0.5, 0.15]), LocalLaw(START + 3, 3), [], 0.5)
    c = [j.alphabet.spelling.cell(k) for k in alphabet]
    g = Glyph.from_image(Image.new("RGBA", (6, 4), (5, 33, 9, 120)), text="火", suggested="水")
    h = Glyph.from_image(Image.new("RGBA", (6, 4), (5, 33, 9, 121)))
    return model, j, *c, g, h


def test_groupings(kit):
    model, j, a, b, c, g, h = kit
    docs = [Folio((a, g, b, c, g, h)), Folio((g, c, a)), Folio((g, c, a))]
    result = readings(model, j, docs)
    assert result[0].locations == ((0, 1), (0, 4), (1, 0), (2, 0))
    assert result[0].answer.unique == 2
    assert result[1].locations == ((0, 5),)
    assert result[0].glyph.text is None
    assert len(readings(model, j, docs, per_line=True)) == 4
    assert readings(model, j, [Folio((g, h, g))])[0].answer is None
    assert not readings(model, j, [Folio((a, b, c))])
    with pytest.raises(ValueError):
        readings(model, j, docs, max_types=1)


def test_newlines(kit):
    model, j, a, b, c, g, h = kit
    n = j.alphabet.spelling.cell("\n")
    doc = Folio((n, a, g, b, n, n, b, g, c, n))
    rep = read_signs(model, j, doc)
    assert rep[0]["positions"] == [2, 7] and rep[0]["distinct_windows"] == 2
    byline = read_signs(model, j, doc, per_line=True)
    assert [x["positions"] for x in byline] == [[2], [7]]


def test_cli_exports(kit, tmp_path):
    model, j, a, b, c, g, h = kit
    x = Folio((a, b, c, g, g, h, c))
    d = tmp_path / "ranked"
    manifest = export(model, j, [x], d)
    assert len(manifest["files"]) == 7
    assert load_input(j, d / "input-0.eqg") == x.strip_labels()
    for i, r in enumerate(manifest["suggestions"]):
        y = load_input(j, d / f"options-{i}.eqg")
        assert y == load_input(j, d / f"options-{i}.png")
        assert [j.known(k) for k in y.cells] == [z["letter"] for z in r["answers"]]
        assert Glyph.from_image(Image.open(d / f"sign-{i}.png")).digest == r["shape"]
    with pytest.raises(FileExistsError):
        export(model, j, [x], d)
