"""Keep source bytes and retrieval history private. Extract only the four permitted streams."""

from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import tarfile
from time import sleep
from . import study as s
from .study import c

REF = "cffb423077756d04c1bac5bcd45167c86903fbcb"
FILE = "941de4cb2ad5fa7aeb2e37d314468636ce070af7"
TRANSFER = "78428c03a7914ebeb34be690e95ded31ecf98a887144ea135dbd99e560b1d207"
DIR = s.W / "originals"
URLS = {
    "data.tar.bz2": f"https://raw.githubusercontent.com/salesforce/WikiSQL/{REF}/data.tar.bz2"
}
URLS.update(
    {
        f"{key}.json": f"https://www.lcsd.gov.hk/datagovhk/facility/facility-{key}.json"
        for key in ("tc", "sg")
    }
)
READ = {f"{part}{tail}.jsonl" for part in ("dev", "train") for tail in ("", ".tables")}


def copy(name, url):
    output = DIR / name
    entry = DIR / (name + ".fetch")
    if entry.exists():
        rec = c.read(entry)
        c.check(output, rec["sha256"])
        assert rec["url"] == url
        return rec
    before = sorted(DIR.glob(name + ".try*"))
    for attempt in range(len(before), len(before) + 3):
        stamp = datetime.now(timezone.utc).isoformat()
        rt = subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--compressed",
                "--silent",
                "--show-error",
                "--max-time",
                "120",
                "--max-filesize",
                "34000000",
                "--write-out",
                "%{http_code}",
                url,
            ],
            capture_output=True,
        )
        row = dict(
            url=url,
            at=stamp,
            status=rt.stdout[-3:].decode("ascii", "replace"),
            exit=rt.returncode,
        )
        data = rt.stdout[:-3]
        if row["status"] == "200" and rt.returncode == 0 and data:
            if name == "data.tar.bz2":
                assert (
                    len(data) == 26164664
                    and hashlib.sha1(b"blob 26164664\x00" + data).hexdigest() == FILE
                )
            else:
                doc = json.loads(data)
                assert isinstance(doc, list) and doc
            row.update(
                bytes=len(data),
                sha256=c.install(output, lambda f: f.write(data)),
                errors=[c.read(p) for p in before],
            )
            c.save(entry, row)
            print(name, len(data), row["sha256"], flush=True)
            return row
        mark = DIR / (name + f".try{attempt}")
        c.save(mark, row)
        before.append(mark)
        sleep(1 + attempt)
    raise RuntimeError(url)


def main(pin):
    t, b, parent = s.begin(
        "archives",
        [s.R / "archives.py", c.check(s.A / "transfer.md", TRANSFER)],
        "panel",
        pin,
    )
    DIR.mkdir(exist_ok=True)
    receipts = {name: copy(name, url) for name, url in URLS.items()}
    reads = {}
    with tarfile.open(DIR / "data.tar.bz2", mode="r|bz2") as tar:
        for member in tar:
            name = member.name.removeprefix("./").removeprefix("data/")
            if name not in READ:
                continue
            assert name not in reads and member.isfile() and 0 < member.size < 200 << 20
            body = tar.extractfile(member).read()
            assert len(body) == member.size
            if not (DIR / name).exists():
                c.install(DIR / name, lambda f: f.write(body))
            c.check(DIR / name, c.digest(body))
            reads[name] = dict(
                member=member.name,
                bytes=member.size,
                rows=len(body.splitlines()),
                sha256=c.digest(body),
            )
            print(name, reads[name]["rows"], flush=True)
    assert set(reads) == READ
    s.finish(
        "archives",
        t,
        b,
        s.inventory(sorted(DIR.iterdir())),
        urls=receipts,
        streams=reads,
        blob=FILE,
        commit=REF,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
