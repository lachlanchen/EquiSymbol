"""Exercise the actual visual interchange and evidence formats without a fitted reader."""

from pathlib import Path
import json
import pytest

from equisymbol import desk_files as io
from equisymbol.visible_reply import Carrier, material, Display
from radial.stream_folio import Folio
from radial.stream_selection_base import lexicon
from research.reading_kit import start
from . import install

EVIDENCE = Path("evidence/stream-v1/visual-phrases/study/streams")


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


@pytest.mark.parametrize("name", ["selection", "answer", "source_cut"])
def test_pixels(tmp_path, joint, name):
    # Real submitted and quoted pictures, including the unencoded sign.
    old = (EVIDENCE / (name + ".eqg")).read_bytes()
    image = Carrier.receive(joint, old)
    d = Display(joint)
    d.add("ink", image.ink)
    rec = d.seal()["streams"]["ink"]
    files = io.save_stream(joint, rec, tmp_path, "return")
    assert (tmp_path / files["packet"]).read_bytes() == old
    assert (files["text"] is None) == bool(image.unidentified)
    assert material(joint, io.material(tmp_path, ("packet", files["packet"]))) == image.ink
    names = json.dumps([f["name"] for f in files["frames"]])
    assert material(joint, io.material(tmp_path, ("frames", names))) == image.ink
    if name == "selection":
        assert len(image.unidentified) == 1 and len(image.ink) == 9
    with pytest.raises(ValueError):
        io.save_stream(joint, dict(rec, sha256="a" * 64), tmp_path, "bad")


def test_questions():
    p = io.parser("find")
    args = p.parse_args(
        "--tokens [1,2] --question 早安 --question-tokens [1] --question-image x.png --output test".split()
    )
    assert args.source == [("tokens", "[1,2]")] and args.questions == [
        ("text", "早安"),
        ("tokens", "[1]"),
        ("image", "x.png"),
    ]
    for command in ("--image a --image b", "--image a --lookup", "--text x --tokens [2]"):
        with pytest.raises(SystemExit):
            p.parse_args((command + " --question why --output test").split())


def test_multi_frame(tmp_path, joint):
    ink = Folio.read((EVIDENCE / "selection.png").read_bytes()).strip_labels()
    long = Folio(ink.cells * 120)
    d = Display(joint)
    d.add("ink", long)
    obj = io.save_stream(joint, d.seal()["streams"]["ink"], tmp_path, "long")
    names = [v["name"] for v in obj["frames"]]
    assert len(names) > 1 and len(names) == len(set(names))
    assert material(joint, io.material(tmp_path, ("frames", json.dumps(names)))) == long
    assert obj["count"] == 1080


def test_asset_validation(tmp_path):
    f = Path("equisymbol/desk_files.py")
    table = {}
    for name in ["../a", "/tmp"]:
        with pytest.raises(ValueError):
            install.copy_to(f, tmp_path, table, name, "python")
    with pytest.raises(ValueError):
        install.copy_to(f, tmp_path, table, "tool", "python", pin="0" * 64)
    install.copy_to(f, tmp_path, table, "tool", "python", pin=start.digest(f))
    with pytest.raises(ValueError):
        install.copy_to(f, tmp_path, table, "tool", "python")


def test_only_matching_model():
    model = {"arm": "forecast", "format": "equisymbol.phrase.v1"}
    assert install.mode(model, None, None) == "evidence"
    for i, j in [(None, "long"), ("point", None)]:
        with pytest.raises(ValueError):
            install.mode(model, i, j)
    assert install.mode(dict(model, arm="bound"), "point", "long") == "phrase"
    assert install.mode(dict(model, format="equisymbol.page.v1"), None, None) == "page"
