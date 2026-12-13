"""Input files for the single-character brush experiment. No repository code is executed."""

from hashlib import sha1, sha256
import os
from pathlib import Path
import requests
import time
from research.stream_legend import write, sha

COMMIT = "97b86ff6f36da243cc5de16185f9e82eebec2970"
URL = "https://raw.githubusercontent.com/google/fonts/" + COMMIT + "/ofl/"
PUBLIC = Path("evidence/stream-v1/handwriting/character/")
LOCAL = Path(".local/stream-v1/handwriting/character/")
ROOT = Path(".local/stream-v1/materials/brush")
FIRST = PUBLIC / "materials.md"
PLAN = "323ba51de9256fe8b1483c8055539797537f612ba2607694bf3c0bda5740ab5a"
RECEIPT = PUBLIC / "fonts.json"
FACES = {
    "MaShanZheng": (
        5857936,
        "11bbfb9867d70612158229d037e7a5f622bd0e38",
        4397,
        "9e252e1997092670936a7f1d38560973d919f6b0",
    ),
    "LiuJianMaoCao": (
        4951804,
        "f380deef04a5ee6d5af2c6fba60d1613d831c1aa",
        4406,
        "39751fc29a1f782e5726d7a3a7e3c648c186f536",
    ),
    "ZhiMangXing": (
        4063532,
        "d037d1f00395175de01de33e62957c30a008a1b1",
        4397,
        "8e1e6c70cd7fad5b34f6337c694fed96b5e38884",
    ),
    "LongCang": (
        5162508,
        "363bb08696fe4d3827bd36d3d2fbc028d1205161",
        4390,
        "06a1757ca2ae5ff689aac4b410fffa98cd73dad0",
    ),
}


def font(name):
    return ROOT / name.lower() / (name + "-Regular.ttf")


def obtain(name, license, online=False):
    n, blob, ln, lblob = FACES[name]
    p = font(name)
    if license:
        n, blob = ln, lblob
        p = p.with_name("OFL.txt")
    url = URL + p.relative_to(ROOT).as_posix()
    if p.exists() or not online:
        data = p.read_bytes()
    else:
        with requests.get(url, stream=True, timeout=(15, 45)) as r:
            r.raise_for_status()
            data = r.raw.read(n + 1, decode_content=True)
    if len(data) != n or sha1(f"blob {n}\0".encode() + data).hexdigest() != blob:
        raise ValueError(f"Wrong file {p}")
    if license and b"SIL OPEN FONT LICENSE Version 1.1" not in data:
        raise ValueError("License mismatch")
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        q = p.with_suffix(p.suffix + ".incoming")
        q.write_bytes(data)
        q.chmod(0o444)
        os.replace(q, p)
    return dict(
        name=name,
        development=name == "LongCang",
        file=p.name,
        url=url,
        bytes=len(data),
        oid=blob,
        sha=sha256(data).hexdigest(),
    )


def inputs(online=False):
    if sha(FIRST) != PLAN:
        raise ValueError("Changed source protocol")
    return [obtain(name, lic, online) for name in FACES for lic in (True, False)]


if __name__ == "__main__":
    t = time.perf_counter()
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    files = inputs(True)
    assert files == inputs()
    write(RECEIPT, dict(files=files, binding=PLAN, code=sha(__file__), wall=time.perf_counter() - t))
    print(sha(RECEIPT), sum(x["bytes"] for x in files))
