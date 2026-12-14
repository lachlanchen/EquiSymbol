"""Post-release numerical checks against every class of the original name table."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import resource
import os
import sys
import numpy as np

from radial.stream_direction_range import bin_number, corners, enclosure, survivors
from radial.stream_sign_index import BlockHead, unit
from research import (
    stream_oracle_release as panel,
    compile_stream_oracle as compiler,
    install_stream_oracle as installer,
)
from research.stream_oracle_fit import PUBLIC, LOCAL, publish
from research.stream_legend import read, sha


PLAN = PUBLIC / "projection.md"
SIGN = "65905fb9817252e8c06bb7586b64108d3fa05eeaf918e6ff6794de24dac97d8b"
LEAN = Path("research/formal/StreamDirection.lean")
CHECK = Path("evidence/stream-v1/theory/direction.json")
LAW = "57dc41c29de33bd761eb22dcfff56a6c5bd4927f526ad024095536ae071fffc7"
OUT = PUBLIC / "projection.json"
RAW = LOCAL / "projection.npz"
CODE = LOCAL / "radii.u8"
EPS = 1e-9


def measure(dense, compressed, k, low, high):
    omit = survivors(low, high, epsilon=EPS)
    v = np.maximum((low - dense).max(axis=1), (dense - high).max(axis=1))
    if np.any(v > EPS):
        raise ValueError("Insufficient numerical margin")
    original = dense == dense.max(1, keepdims=True)
    assert omit[original].all()
    best = np.where(omit, dense, -np.inf).argmax(1)
    assert np.array_equal(best, dense.argmax(1))
    alone = omit.sum(1) == 1
    matches = best == compressed.argmax(1)
    return {
        k + "_length": omit.sum(1, dtype=np.int32),
        k + "_violation": v,
        k + "_certified": alone & matches,
        k + "_replaced": alone & ~matches,
    }


def summarize(m, k, code_size, dense_size):
    width = m[k + "_length"]
    return dict(
        smallest=int(width.min()),
        largest=int(width.max()),
        median=float(np.median(width)),
        mean=float(width.mean()),
        singletons=int((width == 1).sum()),
        certified=int(m[k + "_certified"].sum()),
        disproves=int(m[k + "_replaced"].sum()),
        violation=float(m[k + "_violation"].max()),
        comparisons=int(width.sum()),
        index_bytes=code_size,
        including_dense_bytes=code_size + dense_size,
    )


def main(pin, result, verification):
    os.umask(0o077)
    if not __debug__ or OUT.exists() or sha(PLAN) != SIGN or sha(CHECK) != LAW:
        raise ValueError("No repeated grade or changed statements")
    if sha(LEAN) != read(CHECK)["modules"][str(LEAN)]["source"]:
        raise ValueError("Changed proof")
    start = perf_counter()
    _, tag, _, _, meta = installer.settings(pin, result, verification)
    publication = read(compiler.RESULT)["reports"][tag]
    original = compiler.directions(tag, compiler.mapping()[0])
    small = BlockHead.load(compiler.path(tag), publication["sha256"])
    approximate = small.dense()
    ca = np.einsum("ik,ik->i", original, approximate, optimize=False).clip(-1.0, 1.0)
    byte = bin_number(ca)
    CODE.write_bytes(byte.tobytes())
    low, high = corners(np.fromfile(CODE, np.uint8))
    if np.any(low > ca + 1e-14) or np.any(high < ca - 1e-14):
        raise ValueError("Bad bins")
    path = LOCAL / panel.bookname("test", tag)
    with np.load(path) as z:
        probes = z["directions"]
        truth = z["literal_rank"][:, 0]
        released = z["short_rank"][:, 0]
    if len(probes) != meta["counts"]["test"]["total"]:
        raise ValueError("Missing rows")
    parts = []
    for sl in panel.chunks(len(probes), 64):
        v = probes[sl]
        full = np.einsum("ik,jk->ij", unit(v), original, optimize=False)
        scored = small.scores(v)
        assert np.array_equal(full.argmax(1), truth[sl])
        assert np.array_equal(scored.argmax(1), released[sl])
        part = dict(
            tied=(full == full.max(1, keepdims=True)).sum(1) > 1, agree=truth[sl] == released[sl]
        )
        for k, a, b in [("radius", ca, ca), ("sphere", ca, ca), ("byte", low, high)]:
            stats = measure(full, scored, k, *enclosure(scored, a, b, sphere=k != "radius"))
            part.update(stats)
        assert np.all(part["sphere_length"] <= part["radius_length"])
        parts.append(part)
    report = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    with RAW.open("wb") as h:
        np.savez(h, **report)
    with np.load(RAW) as h:
        assert all(np.array_equal(h[k], val) for k, val in report.items())
    s = publication["fitted_bytes"]
    d = publication["dense_bytes"]
    table = {
        k: summarize(report, k, s + (len(ca) if k == "byte" else ca.nbytes), d)
        for k in ("sphere", "byte", "radius")
    }
    out = dict(
        plan=SIGN,
        proof=LAW,
        test=sha(path),
        release=pin,
        assessment=result,
        recount=verification,
        source={
            f: sha(f) for f in ("research/check_stream_direction.py", "radial/stream_direction_range.py")
        },
        archive=sha(RAW),
        one_byte=sha(CODE),
        selected=tag,
        test_images=len(probes),
        directions=len(ca),
        dense_bytes=d,
        code_bytes=s,
        tolerance=EPS,
        exact_ties=int(report["tied"].sum()),
        agreements=int(report["agree"].sum()),
        measures=table,
        seconds=perf_counter() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    publish(OUT, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
