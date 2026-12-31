"""Restore the two test typefaces using the earlier Google Fonts snapshot."""

from hashlib import sha1, sha256
from pathlib import Path
import os
import json
import sys
import requests

ROOT = Path(".local/stream-v1/materials/local-glance")
PIN = "97b86ff6f36da243cc5de16185f9e82eebec2970"
REMOTE = "https://raw.githubusercontent.com/google/fonts/" + PIN + "/ofl/"
DIRECTORY = {
    "zcoolqingkehuangyou": [
        ["METADATA.pb", 687, "45eb5963314c64663c6148ad7a434dc6002646a1"],
        ["OFL.txt", 4419, "bd3df5cf6f237a4afaea70106f8243da07cd8cd8"],
        [
            "ZCOOLQingKeHuangYou-Regular.ttf",
            8328684,
            "982a3b80143268592f573feb196791fbc2330e17",
        ],
    ],
    "zcoolxiaowei": [
        ["METADATA.pb", 615, "e5ff35479757df89b2f9b7c66d889043bcc5d9e2"],
        ["OFL.txt", 4400, "8e5184b269289a6adda77caa05defe3acc309651"],
        [
            "ZCOOLXiaoWei-Regular.ttf",
            6313808,
            "2d8731a231f2e6625b32d96b87f84852e24f9d82",
        ],
    ],
}
FONTS = {
    k: ROOT / k / p
    for k, files in DIRECTORY.items()
    for p, _, _ in files
    if p.endswith(".ttf")
}


def sources(*, obtain=False):
    found = {}
    for face, files in DIRECTORY.items():
        for name, size, oid in files:
            k = face + "/" + name
            path = ROOT / k
            if path.is_symlink():
                raise ValueError(k)
            new = not path.exists()
            if new and obtain:
                r = requests.get(REMOTE + k, timeout=(8, 60))
                r.raise_for_status()
                buf = r.content
            else:
                buf = path.read_bytes()
            header = f"blob {size}\x00".encode()
            if len(buf) != size or sha1(header + buf).hexdigest() != oid:
                raise ValueError("Changed original source " + k)
            if new:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(buf)
                if path.read_bytes() != buf:
                    raise OSError(k)
            found[k] = dict(
                url=REMOTE + k, sha256=sha256(buf).hexdigest(), bytes=size, blob=oid
            )
    return found


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] != ["--obtain"]:
        raise SystemExit("Use --obtain to fetch the test faces and notices.")
    print(json.dumps(sources(obtain=True)))
