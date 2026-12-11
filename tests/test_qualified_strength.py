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


def test_character_bundle_requires_matching_fit_and_retains_failed_parent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = Path("evidence/learned-visual-strength-v1")
    release = Path("evidence/character-chat-v2/result.json")
    folder = Path("models/vision-chat/controls")
    for directory in (parent, release.parent, folder):
        directory.mkdir(parents=True)
    names = dict(bridge="vision-bridge.safetensors", strength="learned-visual-strength.json",
                 specialist="natural-formation.safetensors", choice="word-aware-character-request.json")
    pins = {}
    for key, name in names.items():
        (folder/name).write_bytes(name.encode())
        pins[key] = hashlib.sha256(name.encode()).hexdigest()
    (parent/"result.json").write_text(json.dumps(dict(qualified=True)))
    (parent/"held-freeze.json").write_text(json.dumps(dict(bridge=pins["bridge"],gate=pins["strength"])))
    req = ChatRequest(messages=[dict(role="user",text="Read")],reader="adaptive_bridge")
    release.write_text(json.dumps(dict(qualified=False)))
    with selected_adapter(req) as (_, _, bundle):
        assert bundle.startswith("adaptive-v1/")
    release.write_text(json.dumps(dict(qualified=True,assets=pins)))
    with selected_adapter(req) as (_, paths, bundle):
        assert bundle.split("/")[1:]==[pins[k] for k in ("strength","specialist","choice")]
        assert [p.read_text() for p in paths]==list(names.values())
    (folder/names["choice"]).write_bytes(b"replaced")
    with pytest.raises(CheckpointUnavailable), selected_adapter(req):
        pass


def test_practiced_character_release_binds_previous_and_current_scores(tmp_path,monkeypatch):
    from radial.vision_service import character_weights
    monkeypatch.chdir(tmp_path)
    root=Path("evidence/character-reader-practice")
    root.mkdir(parents=True)
    parent=tmp_path/"parent.json"
    parent.write_text('{"qualified":true}')
    pins=dict(bridge="bridge",strength="strength",choice="choice",specialist="original")
    assert character_weights(parent,pins)==("natural-formation.safetensors","original")
    current=root/"result.json"
    current.write_text(json.dumps(dict(qualified=True,assets=dict(pins,specialist="trained"))))
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    (root/"promotion.json").write_text(json.dumps(dict(previous=digest(parent),result=digest(current),weights="trained")))
    (root/"audit.json").write_text(json.dumps(dict(result=digest(current))))
    assert character_weights(parent,pins)==("paired-character.safetensors","trained")
    current.write_text("{}")
    with pytest.raises(ValueError):
        character_weights(parent,pins)
