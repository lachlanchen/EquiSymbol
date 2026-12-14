"""Reconstruct every extent score from reported half-open cuts, independent of the selector."""

import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median, fmean

import numpy as np

ROOT = Path("evidence/stream-v1/page-encoder/extent/")
RELEASES = {
    "additional": "fdd2f88f5f7783b40803ce99df1bed0663055dc7fd7aa86db601162f4dbe637d",
    "reused": "7715466e6810fc650da3a01df77231eec243a865e0b6f73e2b3cee5b9096c938",
}
OUT = ROOT / "contacts.json"
MODES = ("raw", "length", "nested")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact(cut, answers):
    i, j = cut
    assert 0 <= i < j <= i + 96 and answers
    if cut in answers:
        return "exact"
    if any(i <= a < b <= j for a, b in answers):
        return "excess"
    if any(a <= i < j <= b for a, b in answers):
        return "fragment"
    if any(i < b and j > a for a, b in answers):
        return "crossing"
    return "apart"


def validate(rows):
    observed = {}
    for r in rows:
        ans = r["positions"]
        assert all(0 <= a < b for a, b in ans)
        assert len({tuple(z) for z in ans}) == len(ans)
        assert r["shortest"] == min(b - a for a, b in ans)
        assert set(r["answers"]) == set(MODES)
        same = tuple(r[k] for k in ("lang", "doc", "positions", "track"))
        assert observed.setdefault(r["index"], same) == same
        r["relations"] = {}
        for m in MODES:
            a = r["answers"][m]
            assert a["cells"] == a["right"] - a["left"]
            rel = contact([a["left"], a["right"]], ans)
            assert a["exact"] == (rel == "exact")
            assert a["contains"] == (rel in ("excess", "exact"))
            assert a["touches"] == (rel != "apart")
            assert math.isclose(a["gold"], math.exp(-a["nll"]), rel_tol=1e-12, abs_tol=1e-300)
            r["relations"][m] = rel
    return len(observed)


def transitions(rows, group):
    by_doc = {}
    for i, r in enumerate(rows):
        by_doc.setdefault(r["doc"], []).append(i)
    assert len(rows) == group["n"] and len(by_doc) == group["articles"]
    results = {}
    for m in MODES:
        a = group["methods"][m]
        v = Counter(r["relations"][m] for r in rows)
        assert a["exact"] == v["exact"] and a["excess"] == v["excess"]
        assert a["touch"] == len(rows) - v["apart"]
        assert a["median_cells"] == median(r["answers"][m]["cells"] for r in rows)
        loss = fmean(r["answers"][m]["nll"] for r in rows)
        assert abs(a["negative_log_likelihood"] - loss) < 1e-10
        assert abs(a["milliseconds_median"] - median(r["timing"][m] * 1000 for r in rows)) < 1e-10
        results[m] = dict(v)
    exact = np.asarray([[r["relations"][m] == "exact" for m in MODES] for r in rows], dtype=np.int32)
    total = np.array([len(idx) for idx in by_doc.values()])
    wins = np.array([exact[idx].sum(axis=0) for idx in by_doc.values()])
    boot = np.random.default_rng(829310).integers(len(total), size=(10000, len(total)), dtype=np.int64)
    denominators = total[boot].sum(axis=1)
    for m, n in ((2, 0), (2, 1), (1, 0)):
        a = group["comparisons"][MODES[m] + "-" + MODES[n]]
        delta = exact[:, m] - exact[:, n]
        assert (delta == 1).sum() == a["gains"] and (delta == -1).sum() == a["losses"]
        assert delta.mean() == a["delta"]
        draw = (wins[:, m] - wins[:, n])[boot].sum(axis=1) / denominators
        bounds = np.percentile(draw, [2.5, 97.5])
        np.testing.assert_allclose(bounds, a["interval"], rtol=0, atol=1e-14)
    results["any_exact"] = int(exact.any(axis=1).sum())
    results["raw_to_nested"] = dict(
        sorted(Counter(r["relations"]["raw"] + "-" + r["relations"]["nested"] for r in rows).items())
    )
    return results


def reconstruct(name, pin):
    record = ROOT / (name + ".json")
    ledger = ROOT / (name + ".jsonl.gz")
    assert sha(record) == pin
    report = json.loads(record.read_text())
    assert report["draws"] == 10000 and report["seed"] == 829310 and sha(ledger) == report["ledger"]
    with gzip.open(ledger) as f:
        rows = [json.loads(s) for s in f]
    count = validate(rows)
    fresh = name == "additional"
    assert count == (903 if fresh else 1026) and len(rows) == count * (10 if fresh else 1)
    out = {}
    for key, table in report["results"].items():
        if fresh:
            subset = [r for r in rows if r["reader"] == key]
            assert not any(r["shared"] for r in subset)
            assert len({r["index"] for r in subset}) == len(subset) == count
            table = table["all"]
        else:
            track = dict(calibration="new", separate="repeat", pooled=None)[key]
            subset = [r for r in rows if not track or r["track"] == track]
        out[key] = {
            lang: transitions([r for r in subset if r["lang"] == lang], table[lang])
            for lang in ("en", "zh")
        }
    return dict(sites=len(rows) * 3, intervals=len(out) * 6, tables=out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable verification")
    checks = {k: reconstruct(k, pin) for k, pin in RELEASES.items()}
    raw = (
        json.dumps(
            dict(inputs=RELEASES, checker=sha(Path(__file__)), checks=checks), indent=2, sort_keys=True
        )
        + "\n"
    ).encode()
    if OUT.exists():
        assert raw == OUT.read_bytes()
    else:
        OUT.write_bytes(raw)
    print(
        sha(OUT), sum(d["sites"] for d in checks.values()), sum(d["intervals"] for d in checks.values())
    )
