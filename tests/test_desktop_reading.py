"""Coordinates in the archived transport are JSON arrays even for tuple inputs."""

from copy import deepcopy
from io import BytesIO
import json
from zipfile import ZipFile
import pytest
from research.desktop_reading.emit import sample, delivery
from research.visual_dialogue.common import digest


def pair():
    cell = b"output"
    sha = digest(cell)
    img = dict(sha=sha, image=sha, boxes=[(0, 0, 32, 32)])
    record = dict(
        stop="complete",
        cuts=None,
        page={"sha": sha},
        question={"sha": sha},
        answer=img,
        original=deepcopy(img),
        start=2,
        end=3,
        word=None,
        probability=0.1,
    )
    buffer = BytesIO()
    with ZipFile(buffer, "w") as saved:
        saved.writestr(sha, cell)
    return record, json.loads(json.dumps(record)), {sha: cell}, ZipFile(buffer)


def test_equal_boxes_require_serialized_comparison():
    rec, arch, local, z = pair()
    assert sample.same(rec, arch) == ["answer", "original"]
    with z:
        assert delivery.compare(rec, arch, local, z) == ([], [], 0)
        arch["start"] = 1
        assert delivery.compare(rec, arch, local, z) == (["start"], ["start"], 0)
        arch["stop"] = "unavailable"
        assert delivery.compare(rec, arch, local, z) == (["stop"], ["stop"], None)


def test_mismatched_payload_rejected():
    rec, arch, local, z = pair()
    local[rec["answer"]["sha"]] = b"changed"
    with z, pytest.raises(AssertionError):
        delivery.compare(rec, arch, local, z)
