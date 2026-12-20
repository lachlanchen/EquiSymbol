from pathlib import Path
import json
import pytest
import numpy as np
from PIL import Image
from equisymbol import locate_answer as app
from equisymbol import located as l
from research.visual_localization import release


def test_access_and_output_before_model(tmp_path):
    conf = app.args(
        [
            "--digest",
            "7" * 64,
            "--question",
            "Who?",
            "--page",
            "real.png",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert conf.question == ("text", "Who?") and conf.page == ("image", "real.png")
    assert app.input_value("text", "Who?", None, question=True) == "Who?"
    with pytest.raises(ValueError):
        app.input_value("tokens", "[true]", None)
    with pytest.raises(ValueError):
        app.located_load.validate(tmp_path / "missing", "", ("visual",))
    assert app.located_load.DEFAULT == release.OUT


@pytest.mark.skipif(
    not Path("models/glyph-stream/bytes.json").exists(),
    reason="local transport assets absent",
)
def test_preserve_opaque_and_typed_streams(tmp_path):
    joint = app.lexicon()[1]
    cells = app.input_value("text", "x Y", joint)
    ids = app.Carrier.make(joint, cells).addresses
    assert (
        app.input_value("tokens", json.dumps(list(ids)), joint).strip_labels()
        == cells.strip_labels()
    )
    rgb = Image.fromarray(
        np.random.default_rng(2125).integers(0, 256, (43, 81, 4), dtype=np.uint8)
    )
    blank = l.Glyph.from_image(rgb)
    word = l.Folio((blank,))
    original = l.Words(
        word,
        word,
        l.Folio((blank,) + cells.cells),
        ((0, 0, 81, 43),),
        (0,),
        (0,),
        ((0, 0, 81, 43),),
    )
    files, view = app.export(joint, original)
    files.commit(tmp_path / "reply", dict(streams=view))
    h = tmp_path / "reply"
    assert app.input_value("packet", h / "source.eqg", joint).cells[0] == blank
    assert (
        app.input_value("packet", h / "reading.eqg", joint)
        == original.reading.strip_labels()
    )
    assert (
        Image.open(h / "answer.png").crop((10, 10, 91, 53)).tobytes() == rgb.tobytes()
    )
    assert view["source"]["pictures_without_name"] and not app.answer_strip(l.Folio(()))
