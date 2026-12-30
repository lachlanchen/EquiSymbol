"""File and response checks use small fixtures. No article or model required."""

from base64 import b64encode

import pytest
from research.printed_lines import live
from research.visual_dialogue.common import digest


def sample(blob):
    return dict(
        files={"answer.png": b64encode(blob).decode("ascii")},
        record=dict(
            hashes={"answer.png": digest(blob)},
            hits=[
                dict(page=i + 1, column=1, rectangle=[1, 2, 8, 9], field=i, offset=0)
                for i in range(5)
            ],
            reply=dict(
                source="quote",
                original=dict(eqg="g"),
                proposed=dict(text="one", eqg="h"),
            ),
        ),
    )


def test_locations_separate_from_answer():
    env = live.unpack(sample(b"native"))
    assert all(live.parity(env.record, env.record).values())
    other = live.unpack(sample(b"native"))
    other.record["hits"][4]["page"] += 1
    a = live.parity(env.record, other.record)
    assert not a["address"] and a["decision"] and a["files"]
    other.record["reply"]["original"]["eqg"] = "different"
    assert not live.parity(other.record, env.record)["decision"]


def test_damage_and_visible_hash():
    bad = sample(b"same")
    bad["files"] = sample(b"other")["files"]
    with pytest.raises(AssertionError):
        live.unpack(bad)
    left = live.unpack(sample(b"native"))
    right = live.unpack(sample(b"second"))
    a = live.parity(left.record, right.record)
    assert a["decision"] and not a["answer"] and not a["files"]
    augmented = {
        **left.record,
        "companion": {"result": "extra"},
        "hashes": {**left.record["hashes"], "writer-ink.png": "other"},
    }
    assert all(live.parity(augmented, left.record).values())
