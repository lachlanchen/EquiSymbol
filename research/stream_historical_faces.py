"""Acquire only pinned, openly licensed training fonts. Never execute release code."""

from __future__ import annotations
from hashlib import sha1, sha256
from pathlib import Path
from zipfile import ZipFile
import os
import requests

ROOT = Path(".local/stream-v1/materials/historical-faces")
BASE = "https://github.com/wainshine/guangeti/releases/download/v1.7.3/"
FAMILY = "https://raw.githubusercontent.com/lxgw/LxgwWenkaiTC/dd9464779864a7d3efa7626498b9a39fa880097a/"
PAIRS = {
    "GuanGeKai-B-v1.2.5.zip": (
        14310087,
        "fce919e25df2587e3f6f193aa3bafabbb40e21948f6297b161997efe111231d6",
    ),
    "GuanGeKai-C-v1.4.0.zip": (
        14892920,
        "613e34334d2d0a3edee88410dd54e2d5348284732c3820495cbf249cfd6f3554",
    ),
    "GuanGeKai-v1.7.3.zip": (
        15162252,
        "ef81446e30e22ec9189333ed1e81db530b12e1ae89c0c3ebdc82a37ec585e96a",
    ),
    "fonts/TTF/LXGWWenKaiTC-Regular.ttf": (15341148, "badae37821982559892cd32082e139b248f8490a"),
    "OFL.txt": (4395, "72694770c120925ea3d0940c2cbf635c85d1dae4"),
}


def verify(name, data):
    n, check = PAIRS[name]
    if len(data) != n:
        raise ValueError("Unexpected asset size")
    digest = sha256(data).hexdigest()
    if len(check) == 40:
        found = sha1(("blob " + str(n) + "\0").encode() + data).hexdigest()
    else:
        found = digest
    if found != check:
        raise ValueError("Font source changed")
    return digest


def fetch():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name in PAIRS:
        p = ROOT / Path(name).name
        link = (BASE if name.endswith(".zip") else FAMILY) + name
        if not p.exists():
            r = requests.get(link, timeout=(10, 75))
            if r.status_code != 200:
                raise RuntimeError(f"{p.name} HTTP {r.status_code}")
            verify(name, r.content)
            tmp = p.with_suffix(p.suffix + ".part")
            tmp.write_bytes(r.content)
            os.replace(tmp, p)
        print(name, verify(name, p.read_bytes()), flush=True)
        if p.suffix == ".zip":
            with ZipFile(p) as source:
                print(
                    [
                        (x, i.file_size)
                        for i in source.infolist()
                        if (x := i.filename).lower().endswith((".ttf", "ofl.txt"))
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    fetch()
