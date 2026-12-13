"""Pin only HCSU's public Tie/Bei material for private evaluation."""

from pathlib import Path
import time
from hashlib import sha256
import re
import sys
import requests
from research.stream_legend import read, write, sha

REVISION = "77b5185a2b1405beea27ba1bc424b06787241bd8"
REPO = "https://huggingface.co/datasets/Tongji209/HCSU"
ROOT = Path(".local/stream-v1/materials/hcsu/")
FOLDER = Path("evidence/stream-v1/handwriting/transfer/")
RECORD = FOLDER / "acquisition.json"
NAMES = (
    "DATA_LICENSE",
    "README.md",
    "bei_annotations.json",
    "tie_annotations.json",
    "bei.zip",
    "tie.zip",
)


def fetch(client, url, cap):
    # Keep signed redirect locations and README contents out of public errors.
    try:
        with client.get(url, timeout=(10, 60), stream=True) as r:
            if r.status_code != 200:
                raise ValueError("Publisher status " + str(r.status_code))
            result = bytearray()
            for blob in r.iter_content(256 * 1024):
                result.extend(blob)
                if len(result) > cap:
                    raise ValueError("Transfer larger than declared")
        return bytes(result)
    except requests.RequestException:
        raise RuntimeError("Transfer incomplete") from None


def ensure(pin):
    if sha(RECORD) != pin:
        raise ValueError("Different receipt")
    report = read(RECORD)
    if report["revision"] != REVISION or set(report["files"]) != set(NAMES):
        raise ValueError("Publication contents")
    for name, item in report["files"].items():
        if sha(ROOT / name) != item["sha256"]:
            raise ValueError("Archive changed")


def main(plan):
    if (
        plan != sha(FOLDER / "sources.md")
        or plan != "3ed0c4624adcbdd654a08e8b4c5d26bbc4794403a9efc71a0734683bc4065145"
    ):
        raise ValueError("Different design")
    if RECORD.exists():
        raise FileExistsError(RECORD)
    start = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Pointers and data license first.
    rows = {}
    with requests.Session() as client:
        raw = {}
        for name in NAMES:
            meta = fetch(client, REPO + "/raw/" + REVISION + "/" + name, 250_000)
            raw[name] = meta
            addr = sha256(meta).hexdigest()
            if name.endswith((".zip", ".json")):
                match = re.fullmatch(
                    rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?",
                    meta,
                )
                if not match:
                    raise ValueError("Not a Git LFS pointer")
                n = int(match[2])
                rows[name] = dict(pointer=addr, sha256=match[1].decode("ascii"), size=n)
            else:
                rows[name] = dict(sha256=addr, size=len(meta))
        if sum(x["size"] for x in rows.values()) > 2**30:
            raise ValueError("Unexpected footprint")
        if b"CC BY-NC 4.0" not in raw["DATA_LICENSE"] or not all(
            k.encode() in raw["README.md"] for k in NAMES[2:]
        ):
            raise ValueError("Unexpected release terms")
        write(ROOT / "pointers.json", dict(commit=REVISION, files=rows))
        for name, row in rows.items():
            dst = ROOT / name
            if dst.exists():
                if sha(dst) != row["sha256"]:
                    raise ValueError("Cached bytes")
                continue
            blob = (
                fetch(client, REPO + "/resolve/" + REVISION + "/" + name, row["size"])
                if "pointer" in row
                else raw[name]
            )
            if len(blob) != row["size"] or sha256(blob).hexdigest() != row["sha256"]:
                raise ValueError("Damaged file")
            tmp = ROOT / (name + ".part")
            tmp.write_bytes(blob)
            tmp.chmod(0o400)
            tmp.replace(dst)
            print(name, len(blob))
    write(
        RECORD,
        dict(
            url=REPO,
            revision=REVISION,
            plan=plan,
            code=sha(__file__),
            files=rows,
            licence="CC BY-NC 4.0",
            seconds=time.monotonic() - start,
        ),
    )
    ensure(sha(RECORD))
    print("verified", sha(RECORD))


if __name__ == "__main__":
    main(*sys.argv[1:])
