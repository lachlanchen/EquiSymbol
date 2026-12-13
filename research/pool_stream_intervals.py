"""Second physical decision from the sealed original posterior, before target access."""

from __future__ import annotations
from base64 import b64encode
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np

from radial.stream_interval_mass import UNIT, decode
from radial.stream_selection_base import lexicon
from radial.stream_visual_answer import output
from research import emit_stream_visual_selection as trial
from research.emit_stream_inline import receipt, cpu
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read

ROOT = trial.ROOT.parent / "surface-sums"
REPORT = trial.FREEZE.parent / "pooled.json"
THEORY = trial.FREEZE.parent.parent / "theory/interval-mass.json"
BIND = "d8d84ab195fb300982cfb6b07fb4fe5e4f90f41184a1f124d909bf4b356cdf73"
PROOF = "research/formal/StreamIntervalMass.lean"
FILES = (
    "research/pool_stream_intervals.py",
    "radial/stream_interval_mass.py",
    str(trial.PLAN),
    str(THEORY),
    PROOF,
)


def pins():
    assert (
        sha(THEORY) == BIND
        and sha(PROOF) == read(THEORY)["modules"][PROOF]["source"]
        and read(THEORY)["count"] == 8
    )
    return {f: sha(f) for f in FILES}


def load(freeze):
    d, rows = trial.verify(freeze)
    cert = read(trial.FREEZE)
    assert cert["secondary"] == trial.PLANNED
    source = trial.ROOT / "posterior.f32"
    offsets = read(trial.ROOT / "locations.json")
    assert len(offsets) == len(d)
    p = 0
    for off, n in sorted(offsets):
        assert 1 <= n <= 960 and p == off
        p += n * 96 * 4
    assert p == source.stat().st_size == cert["trace_bytes"]
    return d, rows, offsets, source


def verified(freeze, pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("No signed surface decisions")
    x = read(REPORT)
    assert x["bindings"] == pins() and x["freeze"] == freeze
    assert all(sha(ROOT / f) == v for f, v in x["files"].items())
    return list(load_rows(ROOT / "rows.jsonl.gz", x["files"]["rows.jsonl.gz"]))


def collect(freeze, file, folder):
    _, joint = lexicon()
    result = []
    elapsed = 0
    tally = Counter()
    written = set()
    docs, records, offsets, path = load(freeze)
    with path.open("rb") as f:
        for i, (row, y, (off, n)) in enumerate(zip(docs, records, offsets, strict=True)):
            x = y["arms"]["joint"]
            q, p = trial.cases.case(joint, row)
            stream = q if p is None else p
            assert n == len(stream) and x["source"] == stream.fingerprint
            f.seek(off)
            weights = np.frombuffer(f.read(n * 96 * 4), dtype="<f4").reshape(n, 96)
            pointer = x["left"] * 96 + x["cells"] - 1
            assert x["probability"] == float(weights.flat[pointer])
            begin = perf_counter()
            a = decode(stream.cells, weights, pointer)
            elapsed += perf_counter() - begin
            answer = output(joint, stream, a.index, a.mass / UNIT, None, "joint-pooled")
            t = answer.receipt()
            member = t["surface"] + ".eqg"
            if member not in written:
                file.writestr(ZipInfo(member), answer.packet)
                written.add(member)
            decision = a.receipt()
            result.append(
                dict(index=i, reply=t, summary=decision, code=b64encode(answer.edges).decode("ascii"))
            )
            tally.update(
                {
                    k: decision[k]
                    for k in (
                        "seeds",
                        "candidates",
                        "occurrences",
                        "positive_below_threshold",
                        "locations",
                    )
                }
            )
            tally["ties"] += len(a.winner_address) > 1
            tally["distinct_from_primary"] += int(t["sha256"] != x["sha256"])
            tally["different_address"] += int(a.index != pointer)
            if (i + 1) % 1024 == 0:
                print("reductions", i + 1, tally["locations"], tally["seeds"], elapsed, flush=True)
    save_rows(folder / "rows.jsonl.gz", result)
    return dict(
        requests=len(result),
        distinct_packets=len(written),
        reduction_seconds=elapsed,
        counts=dict(tally),
    )


def main(freeze):
    tic = perf_counter()
    cg = cpu()
    fixed = pins()
    assert not REPORT.exists() and not ROOT.exists()
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        home = Path(folder)
        with ZipFile(home / "answers.zip", "w") as z:
            result = collect(freeze, z, home)
        files = {path.name: sha(path) for path in sorted(home.iterdir())}
        assert sha(trial.FREEZE) == freeze and pins() == fixed
        home.rename(ROOT)
    note = dict(bindings=fixed, freeze=freeze, files=files, runtime=receipt(cg, tic), **result)
    write(REPORT, note)
    print("sealed", sha(REPORT), result, note["runtime"])


if __name__ == "__main__":
    main(*sys.argv[1:])
