from hashlib import sha256
import json

import pytest
from research.linked_pages.portable import encode, portable, relocate


def test_reversible(tmp_path):
    bindings = {
        str(tmp_path / "model"): "aa",
        "/usr/share/fonts/Face": "bb",
        "code.py": "cc",
    }
    raw = encode({"bindings": bindings, "calls": 42, "bins": {70: 1, 1080: 8}})
    digest = sha256(raw).hexdigest()
    record = json.loads(portable(raw, digest, tmp_path))
    assert record["bindings"]["$PROJECT/model"] == "aa"
    assert record.pop("original_sha256") == digest
    assert encode(relocate(record, "$PROJECT/", str(tmp_path) + "/")) == raw
    with pytest.raises(ValueError):
        portable(raw, "a" * 64, tmp_path)


def test_forbids_surprises(tmp_path):
    for case in [
        {"bindings": {"/home/reader/doc": "x"}},
        {"bindings": {}, "label": str(tmp_path / "secret")},
        {"bindings": {str(tmp_path / "x"): "x", "$PROJECT/x": "q"}},
        {"bindings": {}, "original_sha256": "a"},
    ]:
        raw = encode(case)
        with pytest.raises(ValueError):
            portable(raw, sha256(raw).hexdigest(), tmp_path)
