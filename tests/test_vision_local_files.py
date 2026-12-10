import hashlib
import json
import pytest
from research.vision_local_files import local_splits_ready, verify_assets


def test_published_receipt_does_not_imply_download(tmp_path):
    text=b"abcd"
    sha=hashlib.sha256(text).hexdigest()
    p=tmp_path/"assets.json"
    p.write_text(json.dumps({"base":{"files":[{"file":"model","bytes":4,"sha256":sha}]}}))
    assert not verify_assets(tmp_path,p)
    (tmp_path/"base").mkdir()
    w=tmp_path/"base/model"
    w.write_bytes(text)
    assert verify_assets(tmp_path,p)
    w.write_bytes(b"dcba")
    with pytest.raises(ValueError):
        verify_assets(tmp_path,p)


def test_all_three_local_manifests_required(tmp_path):
    names=["train","validation","test"]
    p=tmp_path/"data.json"
    p.write_text(json.dumps({s:{"sha256":hashlib.sha256(s.encode()).hexdigest()} for s in names}))
    assert not local_splits_ready(tmp_path,p)
    for s in names:
        (tmp_path/(s+".jsonl")).write_text(s)
    assert local_splits_ready(tmp_path,p)
    (tmp_path/"test.jsonl").write_text("different")
    with pytest.raises(ValueError):
        local_splits_ready(tmp_path,p)
