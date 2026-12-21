from hashlib import sha256
import pytest
from equisymbol import setup_sightline as s


def test_local(tmp_path):
    source = tmp_path / "weights" / "tokenizer.json"
    source.parent.mkdir()
    source.write_bytes(b"abc")
    pin = sha256(b"abc").hexdigest()
    dst = tmp_path / "other" / "tokenizer.json"
    with pytest.raises(FileNotFoundError):
        s.connect(source, dst, pin, install=False)
    assert not dst.parent.exists()
    assert s.connect(source, dst, pin, install=True) == "linked" and dst.samefile(
        source
    )
    assert s.connect(source, dst, pin, install=False) == "available"
    source.write_bytes(b"abd")
    with pytest.raises(ValueError):
        s.connect(source, dst, pin, install=True)
    source.unlink()
    with pytest.raises(ValueError):
        s.connect(source, dst, pin, install=True)
    assert dst.is_symlink()


def test_preserve(tmp_path):
    f = tmp_path / "one"
    f.write_bytes(b"first")
    g = tmp_path / "two"
    g.write_bytes(b"second")
    pin = sha256(f.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        s.connect(f, g, pin, install=True)
    assert g.read_bytes() == b"second" and not g.is_symlink()
    assert s.connect(f, f, pin, install=True) == "available"
