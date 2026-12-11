import hashlib
import json

import pytest

from research.native_terminal import verified_terminal


def test_incomplete_can_resume_and_complete_binds_optimizer_and_weights(tmp_path):
    state = dict(step=70, targets=1234, domains={"pretraining": 1234})
    exit_file = tmp_path / "exit.json"
    exit_file.write_text(json.dumps(dict(complete=False, **state)))
    assert not verified_terminal(tmp_path)
    exit_file.write_text(json.dumps(dict(complete=True, **state)))
    receipt = dict(state)
    for name, field in (("preview.safetensors", "weights"), ("optimizer.pt", "optimizer")):
        payload = name.encode()
        (tmp_path / name).write_bytes(payload)
        receipt[field] = hashlib.sha256(payload).hexdigest()
    (tmp_path / "checkpoint.json").write_text(json.dumps(receipt))
    assert verified_terminal(tmp_path)
    (tmp_path / "optimizer.pt").write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="optimizer.pt"):
        verified_terminal(tmp_path)
