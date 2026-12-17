"""State and submission tests without any scored text or learned parameters."""

from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from PIL import Image
import torch
from radial.stream_folio import Folio, Glyph

from equisymbol import illustrated_pages as ip
from equisymbol.visual_boundaries import Drawing
from .replay import discrepancy, capture, digest


def sample():
    original = Image.new("L", (24, 12), 255)
    original.putpixel((15, 5), 20)
    cell = Glyph.from_image(original.crop((12, 0, 24, 12)))
    second = Glyph.from_image(original.crop((0, 0, 12, 12)))
    marks = [Drawing(18, 0.86, (12, 0, 24, 12)), Drawing(6, 0.8, (0, 0, 12, 12))]
    locations = []

    def proposals(x):
        locations.append(x)
        return original, None, np.array([[0, 0, 24, 12]]), marks

    def rejected(_):
        raise ValueError("No detected centers")

    def question(ink):
        return (np.full(len(ink), -1, np.int32), None, None, project(None, ink.cells))

    def attend(keys, features, runs, q):
        return (1, 2, 0.8, None)

    language = SimpleNamespace(writer=SimpleNamespace(writer=SimpleNamespace(camera=None)))
    base = SimpleNamespace(
        _centers=rejected,
        _question=question,
        register=(),
        device=torch.device("cpu"),
        language=language,
        embeddings=torch.zeros((2, 3)),
        _key=lambda g: 0,
        model=SimpleNamespace(prepare=lambda x: SimpleNamespace(working=SimpleNamespace(visual=x))),
    )
    engine = SimpleNamespace(base=base, attention=attend, proposals=proposals, entries=0)
    return ip.Surface(engine), original, locations, cell, second


def project(camera, images):
    return torch.tensor([[0.0, float(g.pixels()[:, :, 0].min()), 1.0] for g in images])


def test_blank_letters():
    system, image, locations, a, b = sample()
    with patch.object(ip, "optical", project), patch.object(ip.session, "_frame_or_image", lambda x: x):
        page = system.open(image)
        assert page.drawings == (0, 1) and page.slice(0, 2).fingerprint == Folio((b, a)).fingerprint
        assert page.native.field.base.choices.tolist() == [-1, -1]
        assert page.native.field.base.confidence.tolist() == pytest.approx([0.8, 0.86])
        with patch.object(ip.flow, "run_probabilities", side_effect=lambda k, t: t):
            first = page.observe(Folio((a, a, b)))
            second = page.observe(Folio((b,)))
            assert np.array_equal(first.structure, [[0, 1], [0, 1], [1, 0]])
            assert np.array_equal(second.structure, [[1, 0]])
        changed = page.replace(1, b)
        reverted = changed.replace(1, None)
        assert first.keys.tolist() == [0] * 5
        for p, g in zip((page, changed, reverted), (a, b, a), strict=True):
            answer = p.ask(Folio((b,)))
            assert answer["original"].cells[0].digest == a.digest
            assert answer["visual"].cells[0].digest == g.digest
            assert answer["locations"] == [[12, 0, 24, 12]]
        wide = page.observe(Folio((b,) * (ip.LIMIT - 1)))
        assert wide.head is None and wide.field is page.native.field
        assert locations == [image]


def test_record_checks():
    a = {"selection": [{"start": 1, "stop": 2, "probability": 0.00009}]}
    assert discrepancy(a, a)["matched"]
    for key, v in [("probability", 0.0002), ("stop", 1), ("start", True)]:
        b = {"selection": [{**a["selection"][0], key: v}]}
        assert not discrepancy(a, b)["matched"]
    assert discrepancy(a, {"selection": [{**a["selection"][0], "probability": 0.000091}]})["matched"]
    assert not discrepancy(a, {})["matched"]


def test_camera_failure():
    class Failure:
        def open(self, x):
            raise ValueError("Empty")

    page, records, returned, _ = capture(Failure(), None, ("One", "Two"), False)
    assert page is None and records["camera"] is None and not returned
    assert [q["failure"] for q in records["queries"]] == ["camera/ValueError"] * 2


def test_identity_depends_on_pixels():
    _, _, _, a, b = sample()
    assert digest(Folio((a, b))) != digest(Folio((b, a)))
