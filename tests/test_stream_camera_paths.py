from hashlib import sha256

import pytest

from research.complete_stream_writing import separate


def test_never_overwrite_an_independent_model(tmp_path):
    old = tmp_path / "student"
    bank = tmp_path / "teacher"
    old.write_bytes(b"feature")
    digest = sha256(old.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        separate(old, bank, "bad")
    assert old.exists() and not bank.exists()
    bank.write_bytes(b"feature")
    with pytest.raises(FileExistsError):
        separate(old, bank, digest)
    bank.unlink()
    before = old.stat().st_ino
    assert separate(old, bank, digest) == bank and not old.exists()
    assert bank.read_bytes() == b"feature" and bank.stat().st_ino == before
    assert separate(old, bank, digest) == bank
    old.write_bytes(b"student")
    with pytest.raises(FileExistsError):
        separate(old, bank, digest)
    assert old.read_bytes() == b"student" and bank.read_bytes() == b"feature"
