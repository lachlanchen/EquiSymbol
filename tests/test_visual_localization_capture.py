import copy
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from research.visual_localization import capture as cap

a = cap.api


class Reader:
    """Fixture with two locations and one unnameable word."""

    def open(self, raw):
        rgba = a.source_image(raw)
        regions = a.Regions(
            np.asarray([[10, 4, 37, 30], [44, 4, 121, 30]]),
            np.array([0, 0]),
            np.ones(2),
        )
        return SimpleNamespace(
            binding=cap.digest(raw),
            optical=a.px.picture(raw),
            proposals=regions,
            origin=rgba,
        )

    def select(self, page, request):
        return {k: a.Match(0, 1 if k == "geometry" else 2, -3.0) for k in cap.ARMS}

    def output(self, page, match):
        n = match.end
        boxes = a.selected(page.proposals, 0, n)
        original = a.original(page.origin, boxes)
        aligned = a.sv.Words(
            page.proposals.boxes[:n],
            page.proposals.lines[:n],
            page.proposals.scores[:n],
            np.asarray([[0, 9, 19, 2], [0, 20, 39, 4]]),
            np.asarray([0.8, 0.9]),
        )
        return a.subdivide(page.origin, original, boxes, aligned, a.plane.atlas())


@pytest.mark.skipif(
    not Path("models/glyph-stream/bytes.json").exists(),
    reason="local stream assets absent",
)
def test_all_packet_bytes(tmp_path):
    img = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (38, 134, 4), dtype="u1")
    )
    raw = a.png(img)
    doc = dict(
        index=1,
        document="a",
        page=101,
        queries=[dict(id=1, question="What?"), dict(id=4, question="Who?")],
        encoded=cap.digest(raw),
    )
    joint = cap.lexicon()[1]
    f = tmp_path / "output.zip"
    with cap.Archive(f, True, joint) as store:
        row = cap.collect(doc, raw, Reader(), store)
    with cap.Archive(f, False, joint) as store:
        cap.verify_page(store, doc, raw, row)
    assert cap.count([row])["totals"]["unread"] == 8
    for key, out in (
        ("spelling", "name"),
        ("crops", []),
        ("owner", [0]),
        ("text", "name"),
    ):
        example = copy.deepcopy(row)
        example["queries"][0]["results"]["pictured"]["visual"][key] = out
        with cap.Archive(f, False, joint) as store, pytest.raises(
            (AssertionError, ValueError)
        ):
            store.seen = set(store.z.namelist())
            cap.verify_page(store, doc, raw, example)
