import numpy as np
from PIL import Image
import pytest
from radial.stream_folio import Glyph
from research.bilingual_evidence import frame, write, match, small, source


def test_half_open_crop_hash_unscaled():
    photo = Image.new("RGB", (60, 607), (120, 180, 255))
    photo.putpixel((11, 522), (0, 0, 33))
    x = frame.Prints(photo)
    box = (8, 4, 32, 573)
    assert x.take(box) == dict(
        box=list(box), glyph=Glyph.from_image(photo.crop(box)).digest
    )
    assert frame.expand([1, 0, 3, 2], (5, 2), (12, 5)) == [2, 0, 8, 5]
    with pytest.raises(ValueError):
        x.take([-1, 0, 5, 7])


def test_restart_checks_entire_source_and_corruption(tmp_path):
    rows = [dict(id=i * 2, rgb="x", ordinal=i, size=[2, 4]) for i in range(65)]

    def action(j, z, seen):
        z.writestr("a" + str(j), str(j).encode())
        return rows[j] | {"a": 1}

    d = frame.chunks(tmp_path, rows, {}, action, pixels=True)
    copy = frame.chunks(tmp_path, rows, {}, None, pixels=True)
    assert d["parts"] == copy["parts"] and copy["recovered"] == [0, 64]
    doc = d | {"bindings": {}}
    assert [s["a"] for s in frame.items(tmp_path, rows, doc, True)] == [1] * 65
    with pytest.raises(ValueError):
        list(frame.items(tmp_path, rows[:-1], doc, True))
    with pytest.raises(ValueError):
        frame.chunks(tmp_path, rows, {"x": "new"}, action, pixels=True)
    (tmp_path / "part-00064.zip").write_bytes(b"No")
    with pytest.raises(ValueError):
        list(frame.items(tmp_path, rows, doc, True))


def test_unsupported_word_leaves_prior_order_and_has_no_external_score():
    assert match.alphabet("紅色") == dict(spelling=False, auxiliary=False)
    assert match.alphabet("Why?") == dict(spelling=True, auxiliary=False)
    assert match.alphabet("part 1") == dict(spelling=False, auxiliary=False)
    assert match.alphabet("K5") == dict(spelling=True, auxiliary=True)
    base = {k: np.array([0.1, 0.2, 0.2]) for k in match.eye.ARMS}
    base["combined"] = np.array([0.4, 0.3, 0.05])
    rank = {k: np.zeros(3) for k in (*match.CUES, "optical_exchanged")}
    r = match.contest(base, rank)
    assert r["spelling"] == r["optical"] == r["map"] == 1
    assert r["recheck"] == r["combined"] == 0
    rank["optical"][2] = 1
    assert match.contest(base, rank)["optical"] == 2


def test_edges_have_no_labels():
    logits = np.asarray([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]], "<f4")
    row = dict(grid=[1, 2], logits={"distribution": logits.tobytes().hex()})
    mass, edges = write.field(row)
    assert np.allclose(mass.sum(), 1) and edges.shape == (2, 4)
    with pytest.raises(AssertionError):
        write.field(dict(row, grid=[2, 2]))


def test_two_forms_of_question():
    text = "看图。What is the name?"
    assert source.ask(text, True).spelling() == text
    assert source.ask(text).spelling().startswith(text)
    assert small.ARMS == ("binding", "selection", "separation")
