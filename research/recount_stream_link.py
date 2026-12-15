"""Reconstruct font transfer contrasts and CPU parity using saved rows only."""

from pathlib import Path
from hashlib import sha256
import json
import gzip
import statistics
import numpy as np

ROOT = Path("evidence/stream-v1/page-encoder/glance/link/")
RESULT = "f68818257c4e53e67e42513f840bf82b92f1ff2a02fe32a25904568b62be9ae3"
COST = "5ad7f7474ba30b8a3a4a865d51219a5246a618ce776fefa3c138f81f73859841"


def asset(f, digest):
    record = (ROOT / f).read_bytes()
    assert sha256(record).hexdigest() == digest
    if f.endswith(".gz"):
        return list(map(json.loads, gzip.decompress(record).splitlines()))
    return json.loads(record)


def recount():
    score, clock = asset("result.json", RESULT), asset("cpu.json", COST)
    assert clock["grade"] == RESULT
    s = score["statistics"]
    records = asset("scores.jsonl.gz", score["ledger"])
    times = asset("durations.jsonl.gz", clock["observations"])
    assert len(times) == 6208 and len(records) == 776 and s["draws"] == 10000
    count = windows = 0
    for name, g in s["groups"].items():
        lang, v, *extra = name.split("_")
        rr = [
            r
            for r in records
            if r["view"] == v and r["language"] == lang and (not extra or r["forms_all"])
        ]
        n = len(rr)
        assert n == len(set(q["group"] for q in rr)) == g["n"]
        outputs = {
            model: np.array([int(q["answers"][model]["exact"]) for q in rr]) for model in g["scores"]
        }
        for a, z in outputs.items():
            assert z.sum() == g["scores"][a]["exact"]
            count += 1
        idx = np.random.default_rng(s["seed"]).integers(n, size=(s["draws"], n))
        for key, d in g["comparisons"].items():
            first, second = key.split("_over_")
            dif = outputs[first] - outputs[second]
            assert (dif > 0).sum() == d["gains"] and (dif < 0).sum() == d["losses"]
            assert abs(dif.sum() / n - d["difference"]) < 1e-12
            est = (outputs[first][idx].sum(1) - outputs[second][idx].sum(1)) / n
            np.testing.assert_allclose(
                np.percentile(est, [2.5, 97.5]), d["interval"], rtol=0, atol=1e-12
            )
            windows += 1
    for a in ("exact", "learned"):
        passes = []
        for run in range(4):
            calls = [r for r in times if r["arm"] == a and r["round"] == run]
            assert (
                len(calls) == 776 and len({(q["case"], q["view"], q["language"]) for q in calls}) == 776
            )
            assert all(q["address"] and q["original"] for q in calls)
            if run:
                passes.append(sum(r["seconds"] for r in calls) / 776)
        assert abs(statistics.median(passes) - clock["stats"][a]["seconds_per_request"]) < 1e-12
    return dict(
        result=RESULT,
        cpu=COST,
        records=len(records),
        choices=count,
        intervals=windows,
        calls=len(times),
        program=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    result = recount()
    doc = ROOT / "recount.json"
    s = json.dumps(result, indent=2) + "\n"
    if doc.exists():
        assert doc.read_text() == s
    else:
        doc.write_text(s)
    print(sha256(doc.read_bytes()).hexdigest(), result["choices"], result["intervals"], result["calls"])
