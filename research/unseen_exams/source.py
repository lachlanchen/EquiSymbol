"""Recover the author's two releases once, keeping test wording private."""

from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen
import os

from . import study as s
from .study import c

REVISION = "1f41682ebb684d63afe7c583c8f38e137fc8a826"
BLOBS = {
    "d-train": "6c3a8c25382266b8fd2d012fa66a0163a753f765",
    "m-train": "2cdc3feacd93988c916099a23fd35a80a286f8e1",
    "d-dev": "05f2622cce8aed0df95b8c457c2bcb84f4b5ed7e",
    "m-dev": "32f7aa82d01a23e88d1e37eb21b4289fc008975a",
    "d-test": "df6b54edaf50f8e1bf95ba606b512472bdaeb788",
    "m-test": "fd52154962dd765a4fd381012049435d2706f829",
}
NOTICE = "af9853d32bd24e04354b53270720302b564f7777"


def verify(raw, blob):
    if sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != blob:
        raise ValueError("Wrong publisher object")
    return raw


def source(name):
    root = s.RAW if name.endswith("-test") else s.HERE
    return root / "data" / ("c3-" + name + ".json")


def corpus(name):
    return c.orjson.loads(verify(source(name).read_bytes(), BLOBS[name]))


def fetch():
    os.umask(0o077)
    s.RAW.mkdir(mode=0o700, exist_ok=True)
    if s.RAW.is_symlink() or s.RAW.stat().st_mode & 0o077:
        raise PermissionError(s.RAW)
    notice = s.RAW / "license.txt"
    raw = verify((s.HERE / "license.txt").read_bytes(), NOTICE)
    if not notice.exists():
        with notice.open("xb") as fp:
            fp.write(raw)
    verify(notice.read_bytes(), NOTICE)
    for key in BLOBS:
        path = source(key)
        if key.endswith("-test") and not path.exists():
            path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            loc = path.relative_to(s.RAW).as_posix()
            with urlopen(
                f"https://raw.githubusercontent.com/nlpdata/c3/{REVISION}/{loc}",
                timeout=60,
            ) as fp:
                raw = verify(fp.read(2_000_001), BLOBS[key])
            with path.open("xb") as fp:
                fp.write(raw)
        verify(Path(path).read_bytes(), BLOBS[key])
    return c.pins([source(k) for k in BLOBS] + [notice])


if __name__ == "__main__":
    c.check(s.A / "protocol.md", s.PLAN)
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    s.W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if s.W.is_symlink() or s.W.stat().st_mode & 0o077:
        raise PermissionError(s.W)
    print({Path(k).name: h for k, h in fetch().items()})
