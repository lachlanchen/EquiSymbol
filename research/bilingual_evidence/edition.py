"""Download the public releases into private storage. No archive is extracted."""

from __future__ import annotations
from pathlib import Path
import re
import requests

from . import study as s
from .study import c

REPOSITORY = "https://github.com/xinke-wang/EST-VQA"
VERSION = "533eb7aad1dbb4610a0179ff8d4135fc19d998ac"
RELEASE = {
    "train.json": (
        "1M3fWhFWltjM_nFR0ALynUIwXatwKXb26",
        4330387,
        "33afbb6067aa774c76e80b9616f9969ee6017dac2c5de732786b546be35d3e16",
    ),
    "test.json": (
        "1NUW2GJhqlpOmNEGic7_4wClzCIUH0NPW",
        1009464,
        "d6922344291a78f7e92f3a443c4cbb8f0f5977f4edd89c6c905c393d78785f97",
    ),
    "test.zip": (
        "1oP7dkEApOaU1I0QvJbvl0gDCM_ig5Vgb",
        1057922871,
        "3f99a2633bb978b0cfcf2d3163130e7738930cc976575bc2a395d5013d782b2d",
    ),
    "train.zip": (
        "15q8Hqx3uQm8mx4w3PZtactJVe1BRXug5",
        4478116583,
        "7dbc7ae7c514ea9f4fe69e72b455f0869238581a68ee3c1e9381f50f28d02f56",
    ),
}
CODE = {
    "eval.py": "fc904cfb1a3e6214a0bc3de40a25d1324c16a2064842ff55ca3e509148c66505",
    "README.md": "6b62caf30f17cf3df66ffeb5bcf4bf1ac78e0718f8003b0a0f0f611edf8e9bb9",
    "requirements.txt": "bedb2d828fe56a9cb6e488c27c06483b3eece2bc5a89d889c3fac435f6f581f6",
}


def pins():
    return {k: v[-1] for k, v in RELEASE.items()} | CODE


def original(name):
    path = s.IN / name
    if name in RELEASE and path.stat().st_size != RELEASE[name][1]:
        raise ValueError("Incomplete download")
    return c.check(path, pins()[name])


def download(name):
    if name in CODE:
        url = f"https://raw.githubusercontent.com/xinke-wang/EST-VQA/{VERSION}/{name}"
        size = None
    else:
        fid, size, _ = RELEASE[name]
        url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    dest = s.IN / name
    if dest.exists():
        return original(name)
    pin = pins()[name]
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Unknown edition")
    part = Path(str(dest) + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if not (offset and offset == size):
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(url, headers=headers, timeout=(15, 120), stream=True) as r:
            r.raise_for_status()
            if offset and (
                r.status_code != 206
                or not r.headers["Content-Range"].startswith(f"bytes {offset}-")
            ):
                raise IOError("No verified resumption")
            with part.open("ab" if offset else "xb") as out:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
    c.check(part, pin)
    part.rename(dest)
    return original(name)


def main():
    s.IN.mkdir(parents=True, exist_ok=True, mode=0o700)
    s.private()
    for name in pins():
        print(download(name).name, pins()[name], flush=True)


if __name__ == "__main__":
    main()
