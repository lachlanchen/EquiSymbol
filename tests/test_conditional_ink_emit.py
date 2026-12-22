"""Physical output and law checks with no study questions and no fitted parameters."""

from collections import Counter
from fractions import Fraction
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from equisymbol.visual_dialogue import (
    reading,
    search_ink,
    conditional_map as f,
    conditional_ink as m,
)
from radial.stream_folio import Glyph
from research.conditional_ink import emit as e, seal as s


def test_kernel_and_fusion():
    rng = np.random.default_rng(16)
    prob = rng.random(21)
    prob /= prob.sum()
    boxes = m.enclose(np.tile([0, 0, 0.5, 0.6], (2073, 1)), (640, 389))
    atoms = np.concatenate(
        (rng.random((21, 2)) * 0.4, 0.4 + 0.6 * rng.random((21, 2))), axis=1
    )
    actual = e.location(boxes, (640, 389), prob, atoms, torch.device("cpu"))
    ref = search_ink.log_map(boxes, (640, 389), prob, atoms)
    np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-13)
    data = {k: rng.normal(size=len(boxes)).astype(np.float32) for k in e.ARRAY}
    data["location"] = actual
    measured = e.scores(data)
    assert tuple(measured) == e.ARMS
    for k, law in s.combination(data).items():
        assert np.array_equal(law, measured[k])


def test_double_count_and_ties():
    a = f.scores(np.array([5.0, 1.0]), np.array([0.0, 3.0]), np.array([0.0, 3.0]))
    assert a["question"].argmax() == a["answer"].argmax() == a["doubled"].argmax() == 0
    assert a["corrected"].argmax() == 1
    assert f.radius((a["corrected"], a["doubled"])) is None
    assert f.radius((np.array([1.0, 1.0]), np.array([3.0, 1.0]))) is None
    p = np.nextafter(0.0, 1.0)
    exact = f.radius((np.array([2.0, 1.0, 1.0]), np.array([p, 0.0, -1.0])))
    assert exact["choice"] == 0
    assert (
        Fraction(int(exact["numerator"]), int(exact["denominator"]))
        == Fraction(float(p)) / 2
    )


def test_all_candidate_pixels_and_provenance():
    torch.manual_seed(4)
    net = m.Model().eval()
    img = Image.new("RGB", (169, 98), "white")
    ImageDraw.Draw(img).text((42, 37), "OCEAN", fill="blue")
    cases = [
        dict(
            question="Name?",
            rgb="one",
            id=1,
            size=list(img.size),
            language="en",
            ordinal=0,
            donor=1,
        ),
        dict(
            question="Where?",
            rgb="two",
            id=2,
            size=[123, 64],
            language="en",
            ordinal=1,
            donor=0,
        ),
    ]
    packets = [reading.take(x).assets()["glyphs.eqg"] for x in ("Ocean", "sky")]
    records = [
        dict(
            packet=e.c.digest(a),
            view=list(img.size),
            grid=[2, 2],
            logits={"distribution": np.zeros((4, 5), "<f4").tobytes().hex()},
        )
        for a in packets
    ]
    out = BytesIO()
    with ZipFile(out, "w") as z:
        res = e.emit(net, cases, records, packets, 0, img, z)
    with ZipFile(out) as z:
        d = e.arrays(z, 0, res["arrays"])
        with pytest.raises(AssertionError):
            e.arrays(z, 0, "junk")
    cnt = Counter()
    assert s.checks(res, d, img, cases, records, packets, cnt) < 1e-11
    assert cnt["crops"] == len(e.ARMS)
    values, bound = f.query(
        net, img, reading.spelled("Name?"), reading.opaque(packets[0])
    )
    assert bound == res["proof"]["corrected"]
    for k, v in values.items():
        assert res["arms"][k]["glyph"] == Glyph.from_image(v["pixels"]).digest
    res["arms"]["corrected"]["glyph"] = "forged"
    with pytest.raises(ValueError, match="pixels"):
        s.checks(res, d, img, cases, records, packets, cnt)
