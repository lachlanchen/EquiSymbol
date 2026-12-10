import fcntl
import hashlib
from radial.vision_device import adapter_snapshot, idle_gpu


def test_restoration_follows_the_hashed_inode_across_promotion(tmp_path):
    weights = tmp_path / "weights"
    with adapter_snapshot(weights) as empty:
        assert empty == (None, None)
    weights.write_bytes(b"previous")
    with adapter_snapshot(weights) as (digest, source):
        temp = tmp_path / "updated"
        temp.write_bytes(b"next")
        temp.replace(weights)
        assert digest == hashlib.sha256(b"previous").hexdigest()
        assert source.read_bytes() == b"previous"


def test_training_has_exclusive_ownership_and_chat_releases_on_error(tmp_path, monkeypatch):
    lease = tmp_path / "lease"
    monkeypatch.setattr("radial.vision_device.available_gpu", lambda idx: "GPU-test")
    with lease.open("w") as train:
        fcntl.flock(train, fcntl.LOCK_EX)
        with idle_gpu("0", lease) as device:
            assert device is None
    try:
        with idle_gpu("0", lease) as device:
            assert device == "GPU-test"
            with idle_gpu("0", lease) as concurrent:
                assert concurrent is None
            raise RuntimeError
    except RuntimeError:
        pass
    with idle_gpu("0", lease) as device:
        assert device == "GPU-test"
