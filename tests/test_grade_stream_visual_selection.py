from __future__ import annotations

from base64 import b64encode
from PIL import Image
import pytest
import numpy as np

from radial.stream_folio import Folio, Glyph
from radial.stream_codec import END, USER
from radial.stream_visual_answer import output
from research import grade_stream_visual_selection as grade
from research import audit_stream_visual_selection as audit
from collections import Counter


def test_paired_points_follow_questions():
    bodies = []
    for method, values in {
        "joint": [[1, 1], [0, 1], [1, 1]],
        "lexical": [[0, 1], [0, 1], [1, 1]],
    }.items():
        for i, pair in enumerate(values):
            for j, yes in enumerate(pair):
                bodies.append(
                    dict(
                        doc=i,
                        slot=j,
                        arm=method,
                        needs_ink=True,
                        can_use_ink=True,
                        same_possible=False,
                        **grade.mark(
                            "a" if yes else "b",
                            ["a"],
                            ["b"],
                            {"a"},
                            {"b"},
                            {"sha256": "a" if yes else "b", "stop": "edge", "anonymous": [0]},
                            None,
                        ),
                    )
                )
    x = grade.answers_one(bodies[::-1])
    assert x["articles"] == 3 and x["measures"]["joint"]["both"] == 2
    assert x["measures"]["joint"]["other"] == 1 and x["measures"]["joint"]["exact_needs_ink"] == 5
    assert x["joint_minus"]["lexical"]["all"]["gains"] == 1
    assert x["joint_minus"]["lexical"]["all"]["lower"] == 0
    assert x["joint_minus"]["lexical"]["accuracy"]["delta"] == pytest.approx(1 / 6)
    with pytest.raises(AssertionError):
        grade.answers_one(bodies[1:])


def test_physical_ambiguity():
    r = grade.mark("µ", ["μ"], ["u"], {"a"}, {"b"}, {"sha256": "a", "stop": "edge"}, None)
    assert r["exact"] and not r["literal"] and r["collision"]
    r = grade.mark("a", ["a"], ["b"], {}, {}, {"stop": "cap"}, False)
    assert not r["exact"] and not r["normalized"]


def test_wire_and_canonical_coordinates():
    codec, j = grade.lexicon()
    img = Glyph.from_image(Image.new("RGBA", (12, 12), (12, 23, 12, 77)), text="A")
    page = Folio((j.alphabet.spelling.cell("A"), img))
    ans = output(j, page, 96, 0.7, 0.3, "joint")
    r = dict(**ans.receipt(), code=b64encode(ans.edges))
    assert grade.packet(j, page, r, ans.packet).cells[0].text is None
    assert audit.coordinate(ans.edges) == (1, 2)
    with pytest.raises(ValueError):
        audit.coordinate(bytes([ans.edges[0] ^ 4]) + ans.edges[1:])
    for wrong in [dict(code=b64encode(ans.edges[:-1])), dict(left=0), dict(sha256=img.digest)]:
        with pytest.raises(AssertionError):
            grade.packet(j, page, r | wrong, ans.packet)
    ids = codec.encode("A")
    assert grade.free_valid(
        codec,
        dict(text="A", valid_utf8=True, ids=ids + [END], stop="eos", logps=[-0.25] * (1 + len(ids))),
    )
    assert not grade.free_valid(
        codec,
        dict(
            text="A", valid_utf8=True, ids=ids + [USER], stop="control", logps=[-0.25] * (1 + len(ids))
        ),
    )


def test_title_controls():
    data = [
        dict(
            doc=i,
            group="dev",
            index=2 * i + j,
            lang=lang,
            present=True,
            hits={"joint": True, "prior": False, "lexical": j == 0},
        )
        for i in range(24)
        for j, lang in enumerate(("en", "zh"))
    ]
    m = grade.by_title(data)["dev"]
    assert m["all"]["all"] == {"joint": 24, "prior": 0, "lexical": 0}
    tally = Counter()
    audit.title_metrics(data, {"dev": m}, tally)
    assert tally["intervals"] == 12
    assert m["zh"]["joint_minus"]["lexical"]["all"]["lower"] == 1.0
    assert np.isclose(m["all"]["joint_minus"]["lexical"]["accuracy"]["lower"], 0.5)
