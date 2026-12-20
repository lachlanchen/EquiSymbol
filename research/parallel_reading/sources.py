"""Obtain the authors' training and evaluation files. No evaluation answer is parsed."""

from hashlib import sha1, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os

import requests

E = Path("evidence/stream-v1/parallel-reading")
W = Path(".local/stream-v1/parallel-reading")
C = Path("research/parallel_reading")
RULE = "b62ae09d1e1fdee3076cb020e7dc0814c2445c801fef5c20028140d0d8a3666a"
CHAT = E.parent / "chat" / "qa-sources.json"
CMATH = "https://raw.githubusercontent.com/XiaoMi/cmath/9fa13ef0b2d03f5a18c1ace7001248d3981d65ea/datasets/"
ORIGINALS = {
    "train.ape.json": (
        "https://raw.githubusercontent.com/Chenny0808/ape210k/52c52ebb517fdcd3dc69e908cc45f8bb0a121094/data/train.ape.json",
        78329415,
        "6713c82ee3b593c92ce9f8420e38911253fdc3ea",
    ),
    "math.jsonl": (
        CMATH + "cmath_dev.jsonl",
        117774,
        "dd2fdb84a9b75e47aed1a3795431dd088181659d",
    ),
    "distractor.jsonl": (
        CMATH + "distractor.jsonl",
        140424,
        "26cdccaba6ae59c504dc353bb3d7267f54a4da5d",
    ),
    "openbook.parquet": (
        "https://huggingface.co/datasets/allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/main/test-00000-of-00001.parquet",
        55535,
        "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3",
    ),
}


def verified(file, length, expected):
    if file.stat().st_size != length:
        raise ValueError(f"Wrong size of {file.name}")
    file_hash = sha256()
    git_hash = sha1(f"blob {length}\0".encode())
    with file.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            file_hash.update(block)
            git_hash.update(block)
    receipt = git_hash.hexdigest() if len(expected) == 40 else file_hash.hexdigest()
    if receipt != expected:
        raise ValueError(f"Unexpected original {file.name}")
    return file_hash.hexdigest()


def existing():
    for obj in json.loads(CHAT.read_bytes())["files"]:
        if obj["key"] == "supervised/science":
            file = W.parent / "corpus" / obj["key"] / obj["name"]
            yield file, verified(file, obj["size"], obj["sha256"])


def fetch():
    assert sha256((E / "protocol.md").read_bytes()).hexdigest() == RULE
    base = W / "data"
    base.mkdir(parents=True, exist_ok=True)
    out = E / "sources.json"
    if out.exists():
        raise FileExistsError(out)
    inputs = {
        str(f): sha256(f.read_bytes()).hexdigest()
        for f in (CHAT, C / "sources.py", E / "protocol.md")
    }
    arcs = {str(k): v for k, v in existing()}
    assert len(arcs) == 2
    entries = {}
    for name, (url, size, expected) in ORIGINALS.items():
        file = base / name
        if not file.exists():
            with NamedTemporaryFile(dir=base) as temp:
                with requests.get(url, stream=True, timeout=(15, 120)) as r:
                    r.raise_for_status()
                    for buf in r.iter_content(1 << 18):
                        temp.write(buf)
                        if temp.tell() > size:
                            raise ValueError("File exceeds published size")
                temp.flush()
                verified(Path(temp.name), size, expected)
                os.link(temp.name, file)
        h = verified(file, size, expected)
        print("verified", name, size, h, flush=True)
        entries[str(file)] = dict(url=url, size=size, source_id=expected, sha256=h)
    record = dict(inputs=inputs, existing=arcs, downloaded=entries)
    payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
    with out.open("x") as f:
        f.write(payload)
    print("pinned", sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    fetch()
