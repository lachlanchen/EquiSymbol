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
