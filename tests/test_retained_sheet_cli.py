from hashlib import sha256
import json
from PIL import Image
import pytest
from equisymbol import read_page as cli
from radial.stream_folio import png

pytest_plugins = ["test_open_sheet_bands"]


@pytest.mark.parametrize("view", ["contrast", "grid", "small"])
def test_optional_views(view, example, tmp_path):
    model, image = example
    path = tmp_path / "q.png"
    path.write_bytes(png(image))
    folder = tmp_path / "r"
    args = cli.arguments(
        [
            "--page",
            str(path),
            "--text",
            "A?",
            "--image",
            str(path),
            "--text",
            "A?",
            "--retain",
            view,
            "--out",
            str(folder),
        ]
    )
    data = cli.run(model, args)
    assert data["view"] == view
    a = data["retention"]
    assert a["weights"] is None and 0 < a["kept"] <= a["sites"]
    for filename, h in a["files"].items():
        assert sha256((folder / filename).read_bytes()).hexdigest() == h
    with Image.open(folder / "sites.png") as mask:
        assert mask.histogram()[255] == a["kept"]
    choices = json.loads((folder / "sites.json").read_bytes())
    assert len(choices["keep"]) == a["kept"]
    assert data["questions"][0]["marks"] == data["questions"][2]["marks"]
    assert data["questions"][1]["channel"] == "visual"


def test_two_choices_forbidden(tmp_path):
    with pytest.raises(SystemExit):
        cli.arguments(
            [
                "--passage",
                "Title",
                "--text",
                "A?",
                "--out",
                str(tmp_path / "r"),
                "--retain",
                "grid",
                "--view",
                "full2560",
            ]
        )
