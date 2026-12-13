"""Fresh image pool from Omniglot. Exclude the already measured challenge pixels."""

from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import os
import re
import sys
import time
from zipfile import ZipFile

import requests
from research import stream_alphabets as kit
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import ROOT, EVIDENCE, read, sha, write

LOCAL = ROOT / "handwriting/pairing"
PUB = EVIDENCE / "handwriting/pairing"
PLAN = PUB / "material.md"
DOC = PUB / "alphabets.json"
META = LOCAL / "members.json"
OLD = "be79f4e76fe88a825f078d8765ed662f2aa81be352479768d7ffc68c67e43da4"
CLAY = "d7f622a8bdd8d1e6ad6167d200aec53292adcb1f90292f4ff64a09050fa83282"
GIT = "8ccde0ed1565641f1fa8c57cdc6ff634e15fc5c1"
FILE = kit.ATLAS / "images_evaluation.zip"
URL = kit.MAIN + "python/" + FILE.name


def authenticate(data):
    header = b"blob " + str(len(data)).encode() + b"\0"
    if hashlib.sha1(header + data).hexdigest() != GIT:
        raise ValueError("Wrong evaluation archive")
    return kit.identity(data)


def acquire():
    if FILE.exists():
        return authenticate(FILE.read_bytes())
    r = requests.get(URL, timeout=75)
    r.raise_for_status()
    key = authenticate(r.content)
    with ZipFile(BytesIO(r.content)) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt archive member")
    tmp = FILE.with_suffix(".download")
    tmp.write_bytes(r.content)
    os.replace(tmp, FILE)
    return key


def verify(pin):
    if not __debug__ or not pin or sha(DOC) != pin:
        raise ValueError("No source pin")
    h = read(DOC)
    assert sha(PLAN) == h["protocol"] and h["helper"] == sha(__file__)
    assert authenticate(FILE.read_bytes()) == h["file"] and sha(META) == h["ledger"]
    return read(META)


def run(plan):
    start = time.perf_counter()
    root = cpu()
    assert __debug__ and sha(PLAN) == plan and not DOC.exists() and not META.exists()
    notice = kit.registered(OLD, "LICENSE")
    key = acquire()
    old = defaultdict(set)
    for domain in ("fit", "dev"):
        for family, letter, raster in kit.background(OLD, domain):
            old[domain].update(kit.identity(x.tobytes()) for x in raster)
    for name, p in kit.challenge(OLD):
        for z in p.values():
            old["challenge"].update(kit.identity(x.tobytes()) for first, x in z)
    assert len(old["challenge"]) == 800
    overlap = Counter()
    panels = defaultdict(Counter)
    used = set()
    identities = set()
    count = Counter()
    ledger = []
    with ZipFile(FILE) as data:
        for member in sorted(data.namelist()):
            if not member.startswith("images_evaluation/") or not member.endswith(".png"):
                continue
            rootname, a, b, c = member.split("/")
            assert re.fullmatch("character[0-9]+", b) and re.fullmatch(r"[0-9]+_[0-9]+\.png", c)
            raw = data.read(member)
            stamp = kit.identity(kit.raster(raw).tobytes())
            panels[a][b] += 1
            rows = {k for k, v in old.items() if stamp in v}
            overlap.update(rows)
            if rows or stamp in used:
                count["seen" if rows else "repeat"] += 1
                continue
            used.add(stamp)
            identities.add((a, b))
            count["included"] += 1
            ledger.append([a, b, member, kit.identity(raw), stamp])
    assert len(panels) == 20 and sum(map(len, panels.values())) == 659
    assert {k for v in panels.values() for k in v.values()} == {20}
    write(META, ledger)
    write(
        DOC,
        dict(
            protocol=plan,
            helper=sha(__file__),
            file=key,
            git=GIT,
            source=URL,
            earlier=OLD,
            notice=notice["files"]["LICENSE"],
            ledger=sha(META),
            teachers="none",
            original=20 * 659,
            overlap=overlap,
            counts=count,
            classes=len(identities),
            alphabets=len({r[0] for r in ledger}),
            smallest=min(sum(k[0] == a for k in identities) for a in panels),
            cost=receipt(root, start),
        ),
    )
    assert verify(sha(DOC)) == ledger
    print("closed", sha(DOC), overlap, count, len(identities))


if __name__ == "__main__":
    run(*sys.argv[1:])
