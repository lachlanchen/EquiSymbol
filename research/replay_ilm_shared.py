"""Independent reduction of the public shape-cache timing and parity counters."""

import json
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np

HOME = Path("evidence/stream-v1/jepa/interactions/grid/reuse")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def replay(expected):
    data = HOME / "result.json"
    if not __debug__ or digest(data) != expected:
        raise ValueError("Run with checks enabled against the signed public record")
    r = json.loads(data.read_bytes())
    assert (
        digest(HOME / "protocol.md") == r["plan"] and digest(HOME.parent / "result.json") == r["study"]
    )
    prior = json.loads((HOME.parent / "result.json").read_bytes())
    assert r["model"] == prior["model"]
    assert all(digest(Path(k)) == v for k, v in r["source"].items())
    assert r["passes"] == 7 and r["answers"] and r["geometry"]
    train = [r["timed"][kind]["verified"] for kind in ("en_train", "zh_train")]
    panels = [r["panels"][kind] for kind in ("mlqa/en", "mlqa/zh", "xquad/en", "xquad/zh")]
    for n, v in zip([374, 529, 1190, 1190, 16, 16], panels + train, strict=True):
        assert v["legal"] >= v["windows"] >= 2 * n
        assert all(v[k] == 2 * n for k in ("requests", "address", "packet", "pixels", "maxima"))
        assert v["max_drift"] == v["differing_scores"] == 0
    summary = {}
    for name, records in [("legacy", panels), ("training", train)]:
        summary[name] = {k: sum(v[k] for v in records) for k in ("requests", "windows", "legal")}
    for lang in ("en_train", "zh_train"):
        t = r["timed"][lang]
        pages = t["pages"]
        assert len(pages) == 4
        for p in pages:
            assert len(p["queries"]) == 4 and p["bytes"] == 128 * p["unique"] + 4 * p["length"]
            assert set(p["loss"]) == {"8", "16", "32", "64"}
        err = max(p["peak"] for p in pages)
        delta = max(e for p in pages for e in p["loss"].values())
        assert 0 <= err < 0.002 and 0 <= delta < 0.005
        groups = {}
        for method in ("torch", "project", "single", "shared", "warm"):
            a = np.asarray([p["times_ns"][method] for p in pages], dtype=np.int64)
            groups[method] = a
            assert a.shape == (4, 7) and np.min(a) > 0
            assert np.median(np.median(a, axis=1)) / 1e6 == t["summary_ms"][method]
        for method, base in [("project", "torch"), ("shared", "single"), ("warm", "single")]:
            d = groups[base] - groups[method]
            contrast = t["contrasts"][method]
            assert contrast["positive"] == int(np.sum(d > 0))
            assert contrast["trials"] == d.size and contrast["median_gain_ms"] == np.median(d) / 1e6
            assert contrast["ratio"] == t["summary_ms"][base] / t["summary_ms"][method]
            assert np.median(d) > 0 and r["faster"][method]
        summary[lang] = dict(
            field_error=err, loss_error=delta, timings=sum(a.size for a in groups.values())
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(replay(*sys.argv[1:]), sort_keys=True))
