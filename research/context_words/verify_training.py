"""Recount the three courses and inspect the saved parameters without running a model."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

ROOT = Path("evidence/stream-v1/context-words")
PRIVATE = Path(".local/stream-v1/context-words")
ARMS = ("direct", "next", "aligned")
TRIAL = "6acef8007da98228dcbf800bbdde2ee6265a3271d06d5f326cc58431149a80c9"


def digest(file):
    h = sha256()
    with file.open("rb") as stream:
        while block := stream.read(1 << 18):
            h.update(block)
    return h.hexdigest()


def read(file, pin):
    assert __debug__ and pin and digest(file) == pin, file
    return json.loads(file.read_bytes())


def weights(file, j):
    total, stationary = sha256(), sha256()
    body = selected = count = 0
    with safe_open(file, framework="numpy") as tensors:
        for key in sorted(tensors.keys()):
            x = tensors.get_tensor(key)
            assert x.dtype == np.float32 and np.isfinite(x).all()
            block = key.encode() + str(x.shape).encode() + x.tobytes()
            total.update(block)
            count += x.size
            if key.startswith(
                ("encoder.layers.", "encoder.finish.", "encoder.separate.", "encoder.out.")
            ):
                body += x.size
            elif key.startswith(("early.", "late.", "blocks.", "ends.")) or key == "length":
                selected += x.size
            else:
                stationary.update(block)
    assert total.hexdigest() == j["final"] != j["job"]["initial"]
    assert stationary.hexdigest() == j["job"]["stationary"]
    assert (body, selected) == tuple(j["job"]["counts"][k] for k in ("body", "selection"))
    assert count + j["job"]["inventory"]["camera"] == j["job"]["stored"]
    return count


def recount(rows, visits, summaries):
    result = []
    previous = 0
    for epoch in range(visits):
        stop = (epoch + 1) * 10477
        blocks = [r for r in rows if previous < r["last"] <= stop]
        for r in blocks:
            assert r["first"] == previous + 1 <= r["last"]
            previous = r["last"]
            assert all(math.isfinite(v) for v in r.values()) and r["seconds"] > 0
            assert 0 <= r["located"] <= r["questions"] and 0 <= r["both"] <= r["pairs"]
            assert r["book_visible"] + r["book_hidden"] == r["book_valid"]
            assert 0 <= r["book_hidden_exact"] <= r["book_hidden"]
            assert 0 <= r["predicted_rows"] <= r["questions"]
        assert previous == stop

        def total(k):
            return sum(r[k] for r in blocks)

        def mean(k, n):
            return math.fsum(r[k] * r[n] for r in blocks) / total(n) if total(n) else None

        assert (total("questions"), total("pairs")) == (335002, 45842)
        result.append(
            dict(
                visit=epoch + 1,
                blocks=len(blocks),
                nll=mean("nll", "questions"),
                cosine=mean("cosine", "predicted_rows"),
                **{k: total(k) for k in summaries},
            )
        )
    assert len(rows) == sum(r["blocks"] for r in result)
    assert {k: sum(r[k] for r in result) for k in summaries} == summaries
    return result


def audit(arm, pin, t):
    j = read(ROOT / f"{arm}.json", pin)
    folder = PRIVATE / arm
    spec = t["measure"][arm]
    assert j["step"] == t["total"] == 41908 and t["reset"] and t["admitted"]
    job = j["job"]
    assert job["trial"] == TRIAL and job["arm"] == arm and job["schedule"] == j["step"]
    assert {k: job[k] for k in spec} == spec and j["origin"] == t["bindings"]["weights"]
    rows = read(folder / "history.json", j["history"])
    assert j["last"] == rows[-1]
    visits = recount(rows, 4, j["counts"])
    for k, gain in [("predicted_rows", "supported"), ("pieces", "pieces"), ("covered", "marks")]:
        factor = (4 if k == "predicted_rows" else 1) if arm != "direct" else 0
        assert j["counts"][k] == factor * job["targets"][gain]
    f = folder / "weights.safetensors"
    assert j["weights"] == digest(f) and f.stat().st_size == j["bytes"]
    stored = weights(f, j)
    checkpoint = read(folder / "cursor.json", j["cursor"])
    assert checkpoint["job"] == job and checkpoint["step"] == j["step"]
    assert checkpoint["tensors"] == j["trained"] and checkpoint["file"] == "recovery-41908.pt"
    assert digest(folder / checkpoint["file"]) == checkpoint["checkpoint"]
    wall = 0.0
    peak = 0
    joules = 0.0
    for run in j["runs"]:
        cost = run["cost"]
        assert not cost["swap"] and cost["allocated"] <= 19 * 2**30 and cost["cgroup_peak"] <= 20 * 2**30
        wall += cost["wall_seconds"]
        peak = max(peak, cost["allocated"])
        end = run.get("after")
        start = run.get("before")
        if end and start and end.get("boards") and start.get("boards") and joules is not None:
            [a], [b] = start["boards"], end["boards"]
            assert a["uuid"] == b["uuid"] and b["millijoules"] >= a["millijoules"]
            joules += (b["millijoules"] - a["millijoules"]) / 1000
        else:
            joules = None
    assert 0 < wall < 7200
    return dict(
        receipt=pin,
        visits=visits,
        weights=j["weights"],
        stored_excluding_eye=stored,
        peak_allocated_bytes=peak,
        whole_board_joules=joules,
        wall_seconds=wall,
    )


def main(*pins):
    assert __debug__ and len(pins) == 3
    t = read(ROOT / "trial.json", TRIAL)
    for name, expected in t["bindings"]["code"].items():
        assert digest(Path(name)) == expected
    result = {arm: audit(arm, pin, t) for arm, pin in zip(ARMS, pins, strict=True)}
    for key in ("roster", "initial", "stationary", "targets"):
        assert all(s[key] == t["measure"]["direct"][key] for s in t["measure"].values())
    assert len({s["weights"] for s in result.values()}) == 3
    for a, b, c in zip(*(r["visits"] for r in result.values()), strict=True):
        for key in ("questions", "pairs", "transfers", "book_hidden", "book_visible"):
            assert a[key] == b[key] == c[key]
        for key in ("covered", "predicted_rows", "pieces"):
            assert a[key] == 0 and b[key] == c[key] > 0
    report = dict(trial=TRIAL, source=digest(Path(__file__)), arms=result)
    target = ROOT / "training.json"
    blob = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if target.exists():
        assert target.read_bytes() == blob
    else:
        with target.open("xb") as out:
            out.write(blob)
    print(digest(target))


if __name__ == "__main__":
    main(*sys.argv[1:])
