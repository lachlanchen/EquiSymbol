import fcntl
import pytest
from research.reader_access.distribute import remove_private_lock


def test_isolated_lock_must_be_empty_and_released(tmp_path):
    p = tmp_path / ".local/multimodal/ilm_gpu0.lock"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    with pytest.raises(ValueError):
        remove_private_lock(tmp_path)
    assert p.read_bytes() == b"x"
    p.write_bytes(b"")
    with p.open("rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            remove_private_lock(tmp_path)
    assert p.is_file()
    assert remove_private_lock(tmp_path)["released"]
    assert not p.exists()
    real = tmp_path / "unrelated"
    real.touch()
    p.symlink_to(real)
    with pytest.raises(ValueError):
        remove_private_lock(tmp_path)
    assert real.exists()
