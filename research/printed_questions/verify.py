"""Recompute letter matches, physical locations and paired intervals without a model."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

PUBLIC = Path("evidence/stream-v1")
PRIVATE = Path(".local/stream-v1")
BENCH = "printed-questions"
PRIOR = "pooled-reader/transfer"
MANUSCRIPT = "answer-prediction/transfer"
SPLITS = ("en-news", "en-reviews", "zh-news", "zh-reviews")
VIEWS = ("image", "text", "question")


def read(path, checksum=None):
    data = path.read_bytes()
    if checksum and sha256(data).hexdigest() != checksum:
        raise ValueError(f"Changed {path.name}")
    if path.suffix == ".gz":
        return [json.loads(x) for x in gzip.decompress(data).splitlines()]
    return json.loads(data)


def compact(s):
    return re.sub(r"\s", "", s)


def scores(string, marks, ranges, rows, optical):
    forms = {string[a:b] for a, b in ranges}
    legal = {compact(s) for s in forms}
    hits = {}
    details = {}
    assert legal and "" not in legal
    for mode, row in rows.items():
        clean = compact(row["text"])
        whole = row["stop"] == "eos"
        right = whole and clean in legal
        n = len(re.findall("(?=" + re.escape(clean) + ")", compact(string))) if clean else 0
        hits[mode] = right
        if mode == "image":
            hits["unique"] = right and n == 1
        details[mode] = dict(
            eos=whole,
            exact=right,
            strict=whole and row["text"] in forms,
            empty=not clean,
            unique=right and n == 1,
            coincident=right and n > 1,
            unsupported=bool(clean) and n == 0,
            on_page=n > 0,
        )
    targets = {tuple(k for k in marks if a <= k < b) for a, b in ranges}
    for arm, record in optical.items():
        selected = set(record["sites"])
        address = tuple(k for k in marks if k in selected)
        value = bool(address) and not record["failed"] and address in targets
        assert bool(record["exact"]) == value
        hits[arm] = value
    return hits, details


def audit(pin):
    if not pin or not __debug__:
        raise ValueError("Use a sealed result")
    result = read(PUBLIC / BENCH / "result.json", pin)
    runs = result["inputs"]
    pages = read(PUBLIC / MANUSCRIPT / "sources.json")
    x = read(PRIVATE / MANUSCRIPT / "inputs.json", pages["inputs"])
    y = read(PRIVATE / MANUSCRIPT / "targets.json", pages["targets"])
    gen = read(PUBLIC / BENCH / "freeze.json", runs["generator"])
    checks = read(PRIVATE / BENCH / "answers.jsonl.gz", gen["answers"])
    q = {(i["id"], i["view"], i["slot"]): i for i in checks}
    earlier = read(PUBLIC / PRIOR / "result.json", runs["pooled"])
    saved = read(PRIVATE / PRIOR / "private-grades.gz", earlier["ledger"])
    prices = read(PUBLIC / PRIOR / "cost.json", runs["clock"])
    assert len(x) == len(y) == len(saved) == 256 and len(checks) == len(q) == 1536
    names = tuple(result["average"])
    series = {s: [] for s in SPLITS}
    by_view = {s: {k: Counter() for k in VIEWS} for s in SPLITS}
    for page, gold, known in zip(x, y, saved, strict=True):
        identity = page["id"]
        key = page["key"]
        assert identity == gold["id"] == known["id"] and key == gold["key"] == known["key"]
        marks = [j for j, c in enumerate(page["passage"]) if compact(c)]
        for i in range(2):
            probe = {v: q[(identity, v, i)] for v in VIEWS}
            assert all(
                r["key"] == key and r["clock"] == (r["view"] == "image" and len(series[key]) < 16)
                for r in probe.values()
            )
            optical = {a: known["image"][a][i] for a in names if a not in VIEWS and a != "unique"}
            good, details = scores(page["passage"], marks, gold["targets"][i], probe, optical)
            for view, tally in details.items():
                by_view[key][view].update(tally)
            series[key].append([int(good[k]) for k in names])
    arrays = np.array([series[k] for k in SPLITS], np.int16)
    assert arrays.shape == (4, 128, len(names)) and result["seed"] == 8127205
    assert result["draws"] == 10000
    distributions = []
    intervals = 0

    def bounds(samples, expect):
        nonlocal intervals
        assert np.allclose(np.quantile(samples, [0.025, 0.975]), expect, atol=1e-12, rtol=0)
        intervals += 1

    def contrast(record, standard, curve, overall=False):
        a, b = [names.index(k) for k in record.split("-")]
        d = standard[..., a] - standard[..., b]
        target = result["effects"][record] if overall else brief["effects"][record]
        assert d.mean() == target["delta"]
        bounds(curve[:, a] - curve[:, b], target["interval"])
        if not overall:
            assert (d == 1).sum() == target["wins"] and (d == -1).sum() == target["losses"]

    for j, (part, grades) in enumerate(zip(SPLITS, arrays, strict=True)):
        brief = result["collections"][part]
        panel = grades.reshape(64, 2, -1).sum(axis=1)
        rng = np.random.default_rng(8127205 + j)
        # Group a multinomial resample by article frequency before taking moments.
        picks = rng.integers(0, 64, size=(10000, 64))
        freq = np.zeros((10000, 64), np.int16)
        np.add.at(freq, (np.arange(len(picks))[:, None], picks), 1)
        curve = (freq.astype(np.int32) @ panel) / 128
        distributions.append(curve)
        for i, method in enumerate(names):
            record = brief["scores"][method]
            assert (
                grades[:, i].sum() == record["exact"] and grades[:16, i].sum() == record["timed_correct"]
            )
            assert list(np.bincount(panel[:, i], minlength=3)) == [
                record[k] for k in ("neither", "one", "both")
            ]
            bounds(curve[:, i], record["interval"])
            if method in VIEWS:
                assert dict(by_view[part][method]) == record["counts"]
        for record in brief["effects"]:
            contrast(record, grades, curve)
    mean = np.mean(distributions, axis=0)
    for pair in result["effects"]:
        contrast(pair, arrays, mean, True)
    assert [result["average"][name] for name in names] == list(arrays.mean(axis=(0, 1)))
    quote = read(PRIVATE / PRIOR / "private-times.gz", prices["ledger"])
    repeats = read(PRIVATE / BENCH / "clock.jsonl.gz", gen["timings"])
    assert all(r["verified"] for r in repeats)
    clock = {}
    for method in ("aligned", "pages", "image"):
        rows = (
            repeats
            if method == "image"
            else [r for r in quote if r["model"] == ("linked" if method == "aligned" else "pages")]
        )
        assert len(rows) == 192
        report = (
            result["price"]["latency"]["image"]
            if method == "image"
            else prices["seconds_and_latency"]["linked" if method == "aligned" else "pages"]
        )
        assert abs(sum(r["ns"] for r in rows) / 1e9 - report["total_seconds"]) < 1e-10
        correct = int(arrays[:, :16, names.index(method)].sum())
        clock[method] = dict(
            calls=192,
            correct_in_64=correct,
            seconds=report["total_seconds"],
            ms_per_correct=report["total_seconds"] * 1000 / (correct * 3),
        )
    return dict(
        result=pin,
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=runs,
        documents=len(x),
        generations=len(q),
        physical=len(x) * 2 * (len(names) - 4),
        paired_and_marginal_intervals=intervals,
        clock=clock,
        totals={k: int(arrays[..., i].sum()) for i, k in enumerate(names)},
        by_language={
            key: {k: int(arrays[s : s + 2, :, i].sum()) for i, k in enumerate(names)}
            for key, s in (("en", 0), ("zh", 2))
        },
    )


if __name__ == "__main__":
    document = audit(*sys.argv[1:])
    out = PUBLIC / BENCH / "recount.json"
    data = json.dumps(document, sort_keys=True, indent=2) + "\n"
    if not out.exists():
        with out.open("x") as f:
            f.write(data)
    assert out.read_text() == data
    print(
        "recount",
        document["totals"],
        document["paired_and_marginal_intervals"],
        sha256(data.encode()).hexdigest(),
    )
