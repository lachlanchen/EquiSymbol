import hashlib
import json
from pathlib import Path

import pytest

from radial.vision_service import ChatRequest, CheckpointUnavailable, selected_adapter


def test_adaptive_checkpoint_requires_both_assets_and_passed_evaluation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("evidence/learned-visual-strength-v1")
    assets = Path("models/vision-chat/controls")
    root.mkdir(parents=True)
    assets.mkdir(parents=True)
    model, gate = assets/"vision-bridge.safetensors", assets/"learned-visual-strength.json"
    model.write_bytes(b"fixture model")
    gate.write_bytes(b"fixture classifier")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (root/"held-freeze.json").write_text(json.dumps(dict(bridge=digest(model),gate=digest(gate))))
    req = ChatRequest(messages=[dict(role="user",text="Read this page")],reader="adaptive_bridge")
    (root/"result.json").write_text('{"qualified":false}')
    with pytest.raises(CheckpointUnavailable), selected_adapter(req):
        pass
    (root/"result.json").write_text('{"qualified":true}')
    with selected_adapter(req) as (weight,sources,bundle):
        assert weight == digest(model)
        assert bundle == "adaptive-v1/"+digest(gate)
        assert [p.read_bytes() for p in sources] == [model.read_bytes(),gate.read_bytes()]
    gate.write_bytes(b"different classifier")
    with pytest.raises(CheckpointUnavailable), selected_adapter(req):
        pass
