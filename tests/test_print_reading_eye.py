"""The feature layer sees physical evidence before any answer is produced."""

from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from radial.stream_image_input import Lines
from radial.stream_vision import Row, Orientation
from equisymbol.visual_dialogue import printed_question as q


def test_ridge_solution_and_shared_fit(tmp_path):
    rng = np.random.default_rng(190)
    x = rng.normal(size=(66, len(q.NAMES)))
    x[:, 8] = 5.0
    raw = rng.choice(2, (len(x), 3))
    sel = q.Selector.fit(x, raw)
    z = q.design(x, sel.mean, sel.std)
    assert np.isfinite(z).all()
    error = z @ sel.weights + sel.bias - raw
    np.testing.assert_allclose(z.T @ error, -32 * sel.weights, rtol=0, atol=1e-9)
    np.testing.assert_allclose(error.sum(0), 0, rtol=0, atol=1e-10)
    m = tmp_path / "weights.npz"
    sel.save(m)
    loaded = q.Selector.load(m)
    assert all(sel.predict(a) == loaded.predict(a) for a in x)
    assert q.Selector.fit(x, raw * 0).predict(x[0])[0] == "photo"
    with pytest.raises(ValueError):
        loaded.predict(np.full(x.shape[1], np.nan))


def test_optical_evidence_with_wrong_proposal():
    class Fake:
        def __call__(self, pic):
            return Lines(
                "一",
                (Row("一", (10, 10, 50, 55), 0.6, ((20, 38, 0.6),), 1.0),),
                Orientation(),
                0.0,
            )

    photo = Image.new("RGB", (166, 66), "white")
    photo.paste("black", (15, 12, 45, 46))
    data = BytesIO()
    photo.save(data, "PNG")
    eye = q.Eye(Fake())
    r = eye.read(data.getvalue())
    assert r.marks.spelling() == "一"
    assert (
        r.capture.folio.cells[0].original().convert("RGB").tobytes()
        == photo.crop(r.capture.folio.cells[0].box).tobytes()
    )
    assert r.evidence()["crops"] != r.evidence()["proposed"]
    assert len(r.evidence()["features"]) == len(q.NAMES)
    assert r.marks.glyphs.cells[0].text is None
    assert r.marks.glyphs.cells[0].suggested is None


def test_unavailable_spelling():
    for x in ("", "  ", "<|im_start|>", "a" * 8193):
        assert q.channel(x) is None
    assert q.channel("二\n十").spelling() == "二\n十"
    assert q.category("一") == "ideograph" and q.category("4") == "number"
