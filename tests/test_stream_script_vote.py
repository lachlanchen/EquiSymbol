from dataclasses import replace
from io import BytesIO
import torch
import numpy as np
from PIL import Image
import pytest

from radial import stream_script_vote as vote, stream_pointer_vision as sight
from radial.stream_folio import Glyph
from research import emit_stream_script_ink as release


def test_optical():
    z = np.full((51, 45), 255, np.uint8)
    z[17:36, 12:16] = 0
    a = Glyph.from_image(Image.fromarray(z), text="春")
    b = replace(a, text="e", suggested="雨")
    c = replace(a, text=None)
    p = vote.optical([a, b, c])
    assert (p == p[0]).all()
    assert p[0].tobytes() == release.ink.old.source.planes(z)
    eye = vote.Ink("field", 109).eval()
    values = vote.observations(eye, p, "cpu")
    idx, prob, style = eye.predict(torch.from_numpy(p))
    assert idx.tolist() == values["name"].tolist()
    np.testing.assert_allclose(prob, values["confidence"])
    np.testing.assert_allclose(style, values["origins"])


def test_per_mark():
    indices = np.array([2, 2, 1, 2], np.int32)
    before = np.zeros(len(indices), sight.INDEX)
    before["value"] = [6, 4, 7, 8]
    signals = np.zeros(2, vote.DETAIL)
    signals["name"] = [0, 1]
    signals["replace"] = [False, True]
    signals["confidence"] = [0.3, 0.75]
    signals["second"] = [0.25, 0.125]
    got = vote.merge(indices, before, signals)
    assert got["value"].tolist() == [1, 1, 7, 1]
    assert got["confidence"].tolist() == [0.75, 0.75, 0, 0.75]
    assert got["second"].tolist() == [0.125, 0.125, 0, 0.125]
    assert before["value"].tolist() == [6, 4, 7, 8]
    with pytest.raises(ValueError):
        vote.merge(indices - 1, before, signals)
    f = BytesIO()
    out = release.Trace(f)
    out(indices, np.zeros((2, 2560), np.uint8), before, signals)
    assert out.batches[0]["n"] == 4
    assert f.getvalue() == before.tobytes() + indices.tobytes() + signals.tobytes()
