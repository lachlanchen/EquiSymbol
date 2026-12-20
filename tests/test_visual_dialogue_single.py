from copy import deepcopy

import pytest
import torch
from equisymbol.visual_dialogue.prompt import IMAGE_ID, Plane, Prompt
from research.visual_dialogue.single import change, chosen, compare


def test_single_choice():
    rows = [
        dict(task="book", subset=t, language=lang)
        for _ in range(3)
        for t, lang in [("law", "en"), ("law", "zh"), ("other", "zh")]
    ]
    assert list(chosen(rows)) == [0, 1, 2, 3, 4, 5]


def test_tie_and_stop():
    a = dict(
        marks="M",
        packet="P",
        record=dict(
            text="ok",
            stop="stop",
            raw="X",
            feedback=[12, 34],
            boundaries=[["word", 2, 1], ["stop", 0, 1]],
        ),
    )
    b = deepcopy(a)
    assert all(change(a, b).values())
    b["record"]["boundaries"][0][-1] = 2
    diff = change(a, b)
    assert (
        diff["text"]
        and diff["packet"]
        and diff["boundaries"]
        and not diff["multiplicity"]
        and not diff["all"]
    )
    b["record"]["stop"] = "close"
    assert not change(a, b)["stop"]
    b["packet"] = "V"
    assert not change(a, b)["packet"]


def test_upload_identity():
    def page(v, dtype=torch.float32):
        return Prompt(
            (IMAGE_ID,), (Plane(torch.full((4, 1536), v, dtype=dtype), (1, 2, 2)),)
        )

    compare(page(0), page(0))
    for other in [page(1), page(0, torch.float16)]:
        with pytest.raises(ValueError):
            compare(page(0), other)
