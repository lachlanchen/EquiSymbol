from hashlib import sha256
import json
import shutil

import pytest
from equisymbol import story_camera as module


def test_complete_evidence(tmp_path):
    for k in ("check", "result", "read", "seal", "sources"):
        shutil.copy(module.PROOF / (k + ".json"), tmp_path)
    assert (
        module.manifest(tmp_path)["reader"]
        == "976d3b74bf5a4c0117d464266b2b9150a581e7f08bfcef2b08a20b96bcdd8b0e"
    )
    path = tmp_path / "seal.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="seal"):
        module.manifest(tmp_path)


def test_gate_must_have_passed(tmp_path):
    for k in ("check", "result", "read", "seal", "sources"):
        shutil.copy(module.PROOF / (k + ".json"), tmp_path)
    data = json.loads((tmp_path / "check.json").read_bytes())
    data["application"] = False
    raw = json.dumps(data).encode()
    (tmp_path / "check.json").write_bytes(raw)
    with pytest.raises(ValueError, match="qualified"):
        module.manifest(tmp_path, sha256(raw).hexdigest())


def test_calling_as_cpu_does_not_claim_comparison():
    with pytest.raises(ValueError, match="English CPU"):
        module.load("cpu")
