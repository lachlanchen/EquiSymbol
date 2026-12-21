from copy import deepcopy
from hashlib import sha256

from PIL import Image
import numpy as np
import pytest

from equisymbol import answer_with_region as area
from equisymbol.visual_dialogue.workspace import encoded
from research.answer_region import inspection, visit


def test_compare_without_text_only_collapse():
    calls = []
    for view in ("photograph", "typed"):
        for label in ("ink", "original", "answer"):
            calls.append(
                dict(
                    id=view + "-" + label,
                    answer=dict(
                        text="page",
                        hash="a" if label != "answer" else "b",
                        complete=True,
                    ),
                    witness=label != "answer",
                )
            )
    verdict = dict(status="crossed", selected="photograph-ink", calls=calls)
    inspection.verify_calls(verdict)
    for k in ("hash", "text", "complete"):
        bad = deepcopy(verdict)
        bad["calls"][3]["answer"][k] = False
        with pytest.raises(AssertionError):
            inspection.verify_calls(bad)
    one = dict(calls=calls[:3], status="one_view_only", selected="photograph-ink")
    inspection.verify_calls(one)
    one["status"] = "crossed"
    with pytest.raises(AssertionError):
        inspection.verify_calls(one)


def test_cut_checker_detects_a_changed_pixel():
    matte = Image.new("RGB", (95, 64), (42, 95, 126))
    data = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    peak = area.r.Predicted(data, 0, 1e-13)
    meta, assets = area.pack_selection(matte, peak, "x")
    region = dict(
        mask=encoded(assets["mask.png"]),
        digest=sha256(assets["mask.png"]).hexdigest(),
        tiles=[
            dict(
                packet=encoded(assets["region.eqg"]),
                id=meta["tiles"][0]["fingerprint"],
                bounds=meta["box"],
            )
        ],
        size=matte.size,
        area=meta["area"],
    )
    visit.verify_cut(region, matte)
    matte.putpixel((90, 55), (0, 0, 0))
    with pytest.raises(AssertionError):
        visit.verify_cut(region, matte)
