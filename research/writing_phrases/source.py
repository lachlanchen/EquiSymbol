"""Acquire exactly the two training files of the committed competition edition."""

import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import requests
from research.idiom_paths.source import c, compare_blob

A = Path("evidence/stream-v1/writing-phrases")
D = Path("research/writing_phrases")
W = Path.home() / ".cache/equisymbol/writing-phrases"
PLAN = "60ccb36562b846f626692ac677b947f2ef61efa642b3f3c302f99489f1a7ee0e"
EDITION = "8902a02dacfb9e762a33d0ba484a2c437724c927277f25541652e7703af7b540"
FILES = ("train.txt", "train_answer.csv")


def edition():
    c.check(A / "protocol.md", PLAN)
    meta = c.read(A / "edition.json", EDITION)
    if set(meta["files"]) != set(FILES) or meta["test"] is not False:
        raise ValueError("Only training files")
    return meta


def validate(path, meta):
    pin = compare_blob(path.read_bytes(), meta["files"][path.name])
    if path.name == FILES[0] and pin != meta["training_sha256"]:
        raise ValueError("Unverified training data")
    if path.stat().st_mode & 0o077:
        raise PermissionError(path.name)
    return pin


def download(name, meta):
    if name not in FILES:
        raise ValueError(name)
    path = W / name
    if path.exists():
        return validate(path, meta)
    size = meta["files"][name][0]
    url = "/".join([meta["source"], "resolve", meta["commit"], meta["folder"], name])
    for suffix in ("?download=true", "", "?download=1"):
        try:
            with NamedTemporaryFile(dir=W) as tmp, requests.get(
                url + suffix, timeout=(12, 90), stream=True
            ) as fetched:
                fetched.raise_for_status()
                for chunk in fetched.iter_content(1024 * 1024):
                    tmp.write(chunk)
                    if tmp.tell() > size:
                        raise ValueError("Download exceeds source length")
                tmp.flush()
                os.fsync(tmp.fileno())
                if tmp.tell() != size:
                    raise ValueError("Short response")
                payload = Path(tmp.name).read_bytes()
                digest = compare_blob(payload, meta["files"][name])
                if name == FILES[0] and digest != meta["training_sha256"]:
                    raise ValueError("Wrong data")
                os.link(tmp.name, path)
            return validate(path, meta)
        except requests.RequestException as exc:
            print(
                name,
                type(exc).__name__,
                exc.response.status_code if exc.response is not None else "-",
                flush=True,
            )
    raise RuntimeError(name)


def main(plan, pin):
    if (plan, pin) != (PLAN, EDITION):
        raise ValueError("Source registration")
    meta = edition()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    if W.stat().st_mode & 0o077:
        raise PermissionError(W.name)
    for name in FILES:
        print(name, download(name, meta), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
