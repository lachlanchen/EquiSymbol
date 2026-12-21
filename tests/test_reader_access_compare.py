"""Preserve every response field across the actual JSON boundary."""

import json
import pytest
from research.reader_access.verify import same


def test_feedback_tuples_follow_json_transport():
    a = dict(
        text="a",
        answer=dict(feedback=(13, 2), boundaries=[(0, 1, 1)]),
        stop="close",
        prompt_positions=30,
        path="vision",
        inputs=dict(page=dict(size=(10, 11))),
        files={
            name: "hash"
            for name in (
                "answer.eqg",
                "answer.png",
                "decisions.eqg",
                "decisions.png",
                "question/glyphs.eqg",
                "page.png",
            )
        },
    )
    b = json.loads(json.dumps(a))
    same(a, b)
    b["answer"]["feedback"][1] = 3
    with pytest.raises(ValueError, match="answer"):
        same(a, b)
    for changed in (
        dict(stop="cap"),
        dict(inputs={}),
        dict(files={**a["files"], "answer.eqg": "different"}),
    ):
        with pytest.raises(ValueError):
            same(a, dict(a, **changed))
