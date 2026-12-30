from hashlib import sha256
import json
import pytest
from research.direct_reader import verify, worker
from equisymbol import direct_reader as r


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "ROOT", tmp_path)
    parts = {k: k + ".bin" if k != "glyph" else r.CAMERA.as_posix() for k in r.PARTS}
    files = {}
    for k, path in parts.items():
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(k.encode())
        files[path] = dict(bytes=p.stat().st_size, sha256=r.digest(p))
    monkeypatch.setattr(r, "CAMERA_SHA", files[parts["glyph"]]["sha256"])
    data = dict(
        parts=parts,
        format=r.FORMAT,
        network="english",
        arm="motion",
        files=files,
        reader="1" * 64,
    )
    path = tmp_path / "index.json"
    path.write_text(json.dumps(data))
    return path, r.digest(path), data


def test_dependency_chain(tmp_path, monkeypatch):
    path, pin, item = fixture(tmp_path, monkeypatch)
    assert r.read(path, pin=pin) == item
    with pytest.raises(ValueError):
        r.read(path, pin=sha256(b"external").hexdigest())
    with pytest.raises(ValueError):
        r.load(path, pin=pin, reader="2" * 64)
    for bad in ("../outside", "/etc/hosts", "./file", "", None):
        with pytest.raises(ValueError):
            r.location(bad)
    camera = tmp_path / r.CAMERA
    camera.write_bytes(b"ghypl")
    with pytest.raises(ValueError):
        r.read(path, pin=pin)
    camera.unlink()
    with pytest.raises(FileNotFoundError):
        r.read(path, pin=pin)


def test_manifest_incomplete(tmp_path, monkeypatch):
    path, pin, item = fixture(tmp_path, monkeypatch)
    del item["parts"]["word0"]
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        r.read(path, pin=r.digest(path))


def test_587_checks_count_errors():
    payload = dict(signals=[{} for _ in range(587)], seconds=[1.0] * 271)
    expected = dict(n=587, errors=0, warm_75_s=15, longer_512_s=256)
    assert verify.through(payload) == expected
    payload["signals"][-1]["error"] = "bad"
    assert verify.through(payload)["errors"] == 1
    payload["signals"][0]["error"] = "bad"
    with pytest.raises(AssertionError):
        verify.through(payload)
    assert worker.represent(dict(a=1, b=2)) == worker.represent(dict(b=2, a=1))
