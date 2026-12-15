"""Exhaust all named coordinates and unique plans across both implementations."""

from pathlib import Path
from itertools import combinations
from hashlib import sha256
import time
import json
import sys
import subprocess
import resource
import os
from radial import form_link as link

ROOT = Path("evidence/stream-v1/ancient/chronicle/wire/")
HASH = "bf37c262de83b8acd134e0fe10ab3ee0d3f00b7f7547b42199b0f722a37b880c"
CODE = tuple(
    map(
        Path,
        (
            "radial/form_link.py",
            "radial/offline/form_link.js",
            "research/verify_form_link.cjs",
            "research/verify_form_link.py",
        ),
    )
)


def walk(prefix=()):
    yield prefix
    for i in range(6):
        if i not in prefix:
            yield from walk(prefix + (i,))


def flip(p, delta):
    return (int.from_bytes(p, "little") ^ delta).to_bytes(46, "little")


def rejected(endpoint, p, why):
    try:
        endpoint.decode(p, 320)
        raise AssertionError(why)
    except ValueError as e:
        assert str(e) == why


def verify():
    cases = list(walk())
    assert len(cases) == len(set(cases)) == 1957
    marks = tuple(bytes([i]) * 1024 for i in (7, 5, 11, 3, 6, 4))
    tx = link.Link(marks)
    rx = link.Link(marks[::-1])
    assert {(a ^ b).bit_count() for a, b in combinations(link.POSITION, 2)} == {160}
    assert {(a ^ b).bit_count() for a, b in combinations(link.SYMBOL, 2)} == {4}
    assert {x.bit_count() for x in link.SYMBOL} == {4}
    small = sum(1 << (319 + i * 8) for i in range(7))
    big = sum(1 << (i * 17 % 319) for i in range(79))
    corrected = rejections = 0
    for j in range(320):
        p = tx.encode(j, ())
        assert tx.decode(flip(p, big), 320) == (j, (), (79,) + (0,) * 7)
        corrected += 1
        rejected(tx, flip(p, big | (1 << (79 * 17 % 319))), "Uncorrectable position")
        rejections += 1
    for j in range(7):
        fields = (j,) if j < 6 else ()
        p = tx.encode(0, fields)
        for i in range(7):
            assert tx.decode(flip(p, 1 << (319 + i)), 320) == (0, fields, (0, 1) + (0,) * 6)
            corrected += 1
            for k in range(i):
                rejected(tx, flip(p, (1 << (319 + i)) | (1 << (319 + k))), "Uncorrectable field")
                rejections += 1
    p = tx.encode(0, (2,))
    bits = int.from_bytes(p, "little") >> 319 & 127
    for v in (p, tx.encode(0, ())):
        rejected(rx, flip(v, (bits ^ link.SYMBOL[-1]) << 326), "Noncanonical list")
    clean = (0,) * 8
    noisy = (79,) + (1,) * 7
    alternate = [tuple(5 - j for j in plan) for plan in cases]
    output = sha256()
    count = 0
    for i in range(320):
        for plan, back in zip(cases, alternate):
            p = tx.encode(i, plan)
            assert rx.decode(p, 320) == (i, back, clean)
            assert tx.decode(flip(p, big | small), 320) == (i, plan, noisy)
            output.update(p)
            count += 1
    return dict(checked=count, digest=output.hexdigest(), corrected=corrected, rejected=rejections)


def main(pin):
    receipt = ROOT / "result.json"
    if (
        not __debug__
        or receipt.exists()
        or not pin == HASH == sha256((ROOT / "design.md").read_bytes()).hexdigest()
    ):
        raise RuntimeError("Verify registration")
    assert len(os.sched_getaffinity(0)) == 1
    t = time.perf_counter()
    a = verify()
    u = time.perf_counter()
    b = json.loads(subprocess.check_output(["node", str(CODE[2])]))
    v = time.perf_counter()
    assert a == {k: b[k] for k in a} and a["checked"] == 626240
    r = dict(
        plan=pin,
        python=a,
        browser=b,
        python_seconds=u - t,
        browser_seconds=v - u,
        seconds=v - t,
        peak_kib=[
            resource.getrusage(owner).ru_maxrss
            for owner in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
        bit_lengths=[319] + [7] * 7,
        hamming=[160] + [4] * 7,
        pair_counts=[51040, 21],
        sources={
            str(f): dict(sha256=sha256(f.read_bytes()).hexdigest(), bytes=f.stat().st_size) for f in CODE
        },
    )
    receipt.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    print(a, u - t, v - u, sha256(receipt.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
