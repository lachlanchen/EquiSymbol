"""Download only requested original validation shards. Verify by publisher hashes."""

from pathlib import Path
import sys
import requests
from research.visual_dialogue import common as c

REPO = "MMMU/MMMU"
REVISION = "876ce5cb130f7f7e290ce4d9984357737d4db5cf"
SUBJECTS = "Accounting Architecture_and_Engineering Art Art_Theory Design Economics Finance Geography History Literature Manage Marketing Math Music Physics Psychology Sociology".split()
ROOT = "https://huggingface.co"
E = c.E.parent / "mixed-reading"
W = c.W.parent / "mixed-reading"
R = c.R.parent / "mixed_reading"
CACHE = Path.home() / ".cache" / "equisymbol" / "mixed-reading" / REVISION


def get(name, expected, count):
    dest = CACHE / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        part = dest.with_suffix(".part")
        url = f"{ROOT}/datasets/{REPO}/resolve/{REVISION}/{name}"
        with requests.get(url, stream=True, timeout=(10, 60)) as res:
            if res.status_code != 200:
                raise RuntimeError((name, res.status_code))
            with part.open("wb") as out:
                for block in res.iter_content(1 << 18):
                    out.write(block)
        c.check(part, expected)
        part.replace(dest)
    c.check(dest, expected)
    assert dest.stat().st_size == count


def fetch(spec):
    timing = c.start()
    path = E / "downloads.json"
    specfile = E / "protocol.md"
    c.check(specfile, spec)
    if path.exists():
        raise FileExistsError(path)
    api = f"{ROOT}/api/datasets/{REPO}/revision/{REVISION}?blobs=true"
    rsp = requests.get(api, timeout=(10, 30))
    rsp.raise_for_status()
    index = rsp.json()
    assert index["sha"] == REVISION
    tree = {f["rfilename"]: f for f in index["siblings"]}
    records = {}
    for subject in SUBJECTS:
        name = subject + "/validation-00000-of-00001.parquet"
        meta = tree[name]
        digest = meta["lfs"]["sha256"]
        count = meta["size"]
        get(name, digest, count)
        records[subject] = dict(path=name, bytes=count, sha256=digest)
        print(subject, count, flush=True)
    payload = dict(
        repository=REPO,
        revision=REVISION,
        files=records,
        bindings={str(specfile): spec, **c.pins([R / "download.py"])},
        cost=c.cost(timing),
    )
    print(c.save(path, payload))


if __name__ == "__main__":
    fetch(*sys.argv[1:])
