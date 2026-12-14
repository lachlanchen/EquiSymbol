"""Fresh unnamed addresses, replacement and reversible reading."""

from dataclasses import replace
from math import log
from types import SimpleNamespace
from pathlib import Path
import pytest
import torch
import cv2
from PIL import Image

from radial.stream_ink_sheet import sheet, unpack
from radial.stream_folio import Folio, Glyph
from radial.stream_scalar import Reading, split
from radial.stream_open_print import OpenPrint, Surface, project, restore
from radial.stream_selection_base import lexicon
from radial.stream_exchange import dumps, loads

ROOT = Path(__file__).resolve().parents[1]


def observation():
    visual = Folio(
        tuple(
            Glyph.from_image(
                Image.new("RGBA", (8, 12), (k + 1, 2, 4, 255)),
                box=(k * 8, 0, k * 8 + 8, 12),
                method="ink",
                text="z",
            )
            for k in range(3)
        )
    )
    return Reading(visual, tuple(map(split, map(ord, "x界z"))), (log(0.95), log(0.1), log(0.91)))


def test_rejection():
    _, joint = lexicon()
    obs = observation()
    m = SimpleNamespace(layout=None)
    v = project(m, obs, confidence=0.9)
    assert v.letters == ("x", None, "z")
    assert v.visual == obs.original
    assert v.origins == (0, 1, 2)
    out = v.named(joint)
    assert out.cells[1] == v.visual.cells[1].anonymous()
    assert joint.known(out.cells[1]) is None
    for f in (v.visual, out):
        assert unpack(sheet(f)).strip_labels() == f.strip_labels()
        assert joint.read(loads(dumps(joint.encode(f)), joint)).cells.strip_labels() == f.strip_labels()
    for c in (False, -1.0, 1.2, float("nan")):
        with pytest.raises(ValueError):
            project(m, obs, confidence=c)


def test_original_sequence_survives_detector_insertion():
    m = SimpleNamespace(layout=None)
    obs = observation()
    extra = Glyph.from_image(Image.new("RGBA", (5, 23), (255, 112, 0, 250)))
    run = SimpleNamespace(
        raw=SimpleNamespace(folio=obs.original),
        origins=(0, None, 2),
        boxes=((0, 0, 8, 12), (9, 0, 14, 23), (16, 0, 24, 12)),
        surface=Folio((extra, extra, extra)),
    )
    v = project(m, obs, combined=run)
    assert v.letters == ("x", None, "z")
    assert v.visual.cells == (obs.original.cells[0], extra, obs.original.cells[2])
    assert obs.original.cells[1].text == "z"
    assert len(obs.original) == 3
    with pytest.raises(ValueError):
        project(m, replace(obs, original=obs.original.strip_labels()), combined=run)
    with pytest.raises(ValueError):
        replace(v, letters=("x", "a", "z"))
    with pytest.raises(ValueError):
        replace(v, origins=(2, None, 0))


def test_literal_marker():
    v = observation()
    key = Surface(v.original, ("a", None, "\ufffc"), (0, 1, 2), (None,) * 3, (None,) * 3)
    assert key.projected == "a\ufffc\ufffc"
    assert key.record()["pictures"] == [1]


def test_unlabelled_model_and_print():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m = OpenPrint.load(illustrated=True)
    before = observation().original
    obs, blind = m.lens.read([before, before.strip_labels()])
    assert obs.digits == blind.digits and obs.logp == blind.logp
    capture = m.observe((ROOT / "evidence/stream-v1/flow/browser/page.png").read_bytes())
    physical = capture.view()
    assert physical.projected.startswith("The camera ")
    assert physical.visual.fingerprint == capture.capture.folio.take(physical.origins).fingerprint
    refused = capture.view(confidence=0.9, regions=True)
    assert refused.record()["pictures"]
    assert refused.visual.fingerprint == physical.visual.fingerprint
    assert not refused.record()["inserted"]


def test_asset_integrity(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        restore(root=tmp_path)
