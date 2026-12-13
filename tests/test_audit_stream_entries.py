"""A second scorer reads synthetic pixels, numeric geometry and failed transports."""

from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from PIL import Image
from radial.stream_entry_vision import Proposal
from radial.stream_sign_readings import native
from research.emit_stream_entries import row_picture
from research.audit_stream_entries import overlap, received
from research.grade_stream_entries import quality


def test_recount_geometry():
    rng = np.random.default_rng(919)
    img = rng.integers(0, 256, (285, 304), dtype=np.uint8)
    labels = [
        dict(left=(0.1, 0.3, 0.2, 0.35), right=(0.25, 0.3, 0.91, 0.41)),
        dict(left=(0.19, 0.43, 0.22, 0.50), right=(0.24, 0.42, 0.81, 0.51)),
    ]
    p1 = dict(box=(75, 82, 255, 110), proposal=dict(word=(0.108, 0.31, 0.15, 0.37)))
    p2 = dict(box=(77, 122, 246, 149), proposal=dict(word=(0.17, 0.43, 0.228, 0.489)))
    preds = [p1, p2, dict(box=(100, 187, 240, 216), proposal=p1["proposal"])]
    v = overlap(preds, labels, img)
    assert v[0, 0, 2] == v[1, 1, 2] == 1 and v[:, :, 2].sum() == 2
    for k in [0, 1]:
        values = quality(dict(rows=labels), k, preds, Image.fromarray(img))
        assert np.allclose(
            v[k, :, :4], np.array([[r[q] for q in ("row", "iou", "strict", "tight")] for r in values])
        )
    assert v[0, 2, :][4] == 0.0 and v[1, 2, 5] == 0.0


def test_geometry_integrity():
    a = Image.new("RGBA", (190, 380), "white")
    options = (Proposal(0.6, (0.07, 0.2, 0.19, 0.25), (0.25, 0.2, 0.93, 0.28)),)
    joint = native()
    blob = BytesIO()
    with ZipFile(blob, "w") as z:
        items = row_picture(z, joint, a, options, 4)
    with ZipFile(blob) as z:
        rec = dict(candidates=items, photo=a, size=a.size)
        assert received(z, set(z.namelist()), 4, joint, rec)["cells"] == 1
        rec["candidates"][0]["stream"] = "0" * 64
        with pytest.raises(AssertionError):
            received(z, set(z.namelist()), 4, joint, rec)
