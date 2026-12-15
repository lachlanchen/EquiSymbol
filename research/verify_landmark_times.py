"""Join three independent single-request traces. No answer key required."""

from pathlib import Path
from hashlib import sha256
import json
import statistics
import gzip
import sys

ROOT = Path("evidence/stream-v1/page-encoder/glance/landmarks")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(pins):
    if len(pins) != 3 or not __debug__:
        raise ValueError("Pass C++, CPU Torch and CUDA result hashes")
    report = {}
    for arm, pin in zip(("portable", "cpu", "cuda"), pins, strict=True):
        folder = ROOT / arm
        record = folder / "result.json"
        if sha(record) != pin:
            raise ValueError(arm)
        x = json.loads(record.read_text())
        assert x["freeze"] == sha(ROOT / "freeze.json")
        if arm == "portable":
            ref = x["panel"]["outputs"]
            series = x["panel"]["ms"]
            mean = x["panel"]["mean_ms"]
            assert len(ref) == 64 and all(r["count"] > 0 for r in ref)
            fields = set(ref[0])
            assert fields == {"index", "begin", "count", "answer", "wire"}
        else:
            ledger = folder / "times.gz"
            assert sha(ledger) == x["ledger"]
            with gzip.open(ledger, "rt") as f:
                rows = [item for item in map(json.loads, f) if item["arm"] == "budget"]
            assert len(rows) == 384
            series = []
            for i in range(6):
                run = [v for v in rows if v["iteration"] == i]
                assert len(run) == 64 and [{k: r[k] for k in fields} for r in run] == ref
                series.append([r["ns"] / 1e6 for r in run])
            mean = x["timing"]["budget/plain"]["mean_ms_per_request"]
        assert len(series) == 6 and all(len(r) == 64 and min(r) > 0 for r in series)
        warm = sum(series[1:], [])
        passes = statistics.median([statistics.mean(row) for row in series[1:]])
        assert abs((statistics.mean(warm) if arm == "portable" else passes) - mean) < 1e-8
        report[arm] = dict(
            receipt=pin,
            warm=320,
            answers=64,
            mean_ms=statistics.mean(warm),
            pass_ms=passes,
            median_ms=statistics.median(warm),
            sweeps_ms=[statistics.mean(row) for row in series],
        )
    return dict(
        script=sha(Path(__file__)), hardware=report, shared=len(ref), repeated=384, fields=sorted(fields)
    )


if __name__ == "__main__":
    result = verify(sys.argv[1:])
    with (ROOT / "portable" / "agreement.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print({k: round(v["mean_ms"], 4) for k, v in result["hardware"].items()})
