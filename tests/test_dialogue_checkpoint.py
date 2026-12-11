import hashlib
import json
from pathlib import Path
import pytest
from radial.vision_service import ChatRequest, CheckpointUnavailable, selected_adapter

def test_dialogue_route_authenticates_the_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req=ChatRequest(reader="human_dialogue_preview",messages=[{"role":"user","text":"Hello"}])
    manifest=Path("evidence/dialogue-stage-v1/training.json")
    weight=Path("models/vision-chat/controls/human-dialogue.safetensors")
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"checkpoint")
    with pytest.raises(CheckpointUnavailable),selected_adapter(req):
        pass
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"checkpoint":hashlib.sha256(b"checkpoint").hexdigest()}))
    with selected_adapter(req) as (_,p,kind):
        assert kind=="long-vision-v1" and p.read_bytes()==b"checkpoint"
    weight.write_bytes(b"changed")
    with pytest.raises(CheckpointUnavailable),selected_adapter(req):
        pass
