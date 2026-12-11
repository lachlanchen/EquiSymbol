import json

import pytest
from radial import vision_evidence_serving as serving


def test_evidence_configuration_is_bound_to_both_parent_and_artifact(tmp_path,monkeypatch):
    active=tmp_path/"active.json"
    config=tmp_path/"weights.json"
    monkeypatch.setattr(serving,"ACTIVE",active)
    monkeypatch.setattr(serving,"CONFIG",config)
    assert serving.configuration("a") is None
    config.write_text("{}")
    key=serving.checksum(config)
    active.write_text(json.dumps(dict(parent="a",config=key)))
    assert serving.configuration(None) is None
    assert serving.configuration("b") is None
    assert serving.configuration("a")==key
    config.write_text("updated")
    with pytest.raises(ValueError,match="changed"):
        serving.configuration("a")


def test_oversized_page_is_rejected_before_evidence_forward():
    import torch
    from radial.vision_evidence import state_feature
    with pytest.raises(ValueError,match="4096-token"):
        state_feature(None,{"input_ids":torch.zeros((1,4097),dtype=torch.long)})
