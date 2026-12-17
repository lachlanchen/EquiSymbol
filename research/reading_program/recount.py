"""Recompute the decision from the saved training-input calls. No model loading."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

PUB = Path("evidence/stream-v1/reading-program")
LOCAL = Path(".local/stream-v1/reading-program")
FACES = ("clean", "jpeg")
BOTH = ("flow", "program")


def check(file, expected):
    if not expected or sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError("Wrong digest " + file.name)


def load(file, expected):
    check(file, expected)
    with gzip.open(file, "rt", encoding="utf8") as f:
        return [json.loads(row) for row in f]


def audit(name, pin):
    path = PUB / (name + ".json")
    check(path, pin)
    x = json.loads(path.read_bytes())
    for file, digest in x["bindings"]["code"].items():
        check(Path(file), digest)
    x0, x1 = [r["boards"][0] for r in x["board"]]
    assert x0["uuid"] == x1["uuid"]
    assert x["joules"] == (x1["millijoules"] - x0["millijoules"]) / 1000
    assert (
        x["cost"]["allocated"] < 19 * 2**30
        and x["cost"]["cgroup_peak"] <= 20 * 2**30
        and x["cost"]["swap"] == 0
    )
    return x, load(LOCAL / (name + ".gz"), x["ledger"])


def timing(values, record):
    assert all(isinstance(i, int) and i > 0 for i in values)
    assert len(values) == record["calls"] and sum(values) / 1e9 == record["seconds"]
    assert record["median_ms"] == statistics.median(values) / 1e6
    p = statistics.quantiles(values, n=100, method="inclusive")[94] / 1e6
    assert abs(record["p95_ms"] - p) < 1e-9


def trial(pin):
    x, rows = audit("training", pin)
    assert len(rows) == 64
    ok = True
    for font in FACES:
        vals = [row for row in rows if row["view"] == font]
        measured = x["summary"]["views"][font]
        assert sorted(r["index"] for r in vals) == list(range(32))
        assert all((v["keys"][0] == v["keys"][1]) == v["reply"] for v in vals)
        for k, n in measured["fields"].items():
            assert sum(row["same"][k] for row in vals) == n
        assert sum(r["reply"] for r in vals) == measured["matched"]
        assert sum(r["repeatable"] for r in vals) == measured["repeatable"]
        assert max(abs(a["scores"][0] - a["scores"][1]) for a in vals) == measured["score"]
        ns = {}
        for method in BOTH:
            durations = [r[method] for a in vals for r in a["times"]]
            assert len(durations) == 160
            timing(durations, measured["timing"][method])
            ns[method] = sum(durations)
        ok &= 10 * ns["program"] <= 9 * ns["flow"] and all(
            v["keys"][0] == v["keys"][1]
            and v["scores"][0] == v["scores"][1]
            and v["repeatable"]
            and all(v["same"].values())
            for v in vals
        )
    assert ok == x["admitted"] == x["summary"]["admitted"]
    return dict(equivalent=sum(r["reply"] for r in rows), pairs=len(rows), timed=640, qualified=ok)


def main(training):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    r = trial(training)
    assert not r["qualified"]
    if (PUB / "replay.json").exists() or (LOCAL / "replay.gz").exists():
        raise ValueError("This training-input trial did not authorize replay")
    data = dict(
        training=training, source=sha256(Path(__file__).read_bytes()).hexdigest(), trial=r, replay=None
    )
    path = PUB / "verification.json"
    body = (json.dumps(data, indent=2) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == body
    else:
        path.write_bytes(body)
    print("verified", sha256(body).hexdigest(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
