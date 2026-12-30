"""Fetch the research split archive once. No question parsing in the fetch."""

import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from research.visual_dialogue import common as c

REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
URL = "https://huggingface.co/datasets/zai-org/LongBench/resolve/" + REV + "/data.zip"
SIZE = 113932529
ROOT = c.HOME / "paired-type"
FILE = ROOT / "longbench.zip"


def main():
    import requests

    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not ROOT.is_symlink() and ROOT.stat().st_mode & 0o077 == 0
    t = perf_counter()
    if not FILE.exists():

        def fetch(handle):
            n = 0
            from hashlib import sha256

            h = sha256()
            with requests.get(URL, timeout=(12, 90), stream=True) as r:
                if r.status_code != 200:
                    raise ValueError("Publisher HTTP status " + str(r.status_code))
                for item in r.iter_content(1 << 20):
                    h.update(item)
                    n += len(item)
                    if n > SIZE:
                        raise ValueError("Unexpected volume")
                    handle.write(item)
            assert n == SIZE and h.hexdigest() == SHA

        c.install(FILE, fetch)
    assert Path(FILE).stat().st_size == SIZE
    with ZipFile(c.check(FILE, SHA)) as book:
        files = [
            (m.filename, m.file_size)
            for m in book.infolist()
            if "multifieldqa_" in m.filename
        ]
        print(REV, SHA, SIZE, files, perf_counter() - t)


if __name__ == "__main__":
    main()
