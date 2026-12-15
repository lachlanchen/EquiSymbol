"""Recount the paired-print release without the network, grade routines or label files."""

import gzip
import json
import sys
import math
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write

ROOT = Path("stream-v1/page-encoder/glance/parallel/paired-ink")
HOME = Path("evidence") / ROOT
PRIVATE = Path(".local") / ROOT
METHODS = "raw links question passage centre rotated".split()


def check(name, pin):
    p = HOME / (name + ".json")
    assert sha(p) == pin
    return read(p)


def cases(name, pin):
    p = PRIVATE / (name + ".gz")
    assert sha(p) == pin
    with gzip.open(p, "rt") as f:
        return list(map(json.loads, f))


def raw_checks(result):
    audit = check("audit", result["audit"])
    freeze = check("freeze", result["freeze"])
    assert audit["freeze"] == result["freeze"]
    replies = cases("responses", freeze["rows"])
    grades = cases("scores", result["observations"])
    pixels = PRIVATE / "samples.zip"
    assert sha(pixels) == freeze["pixels"]
    with ZipFile(pixels) as z:
        keys = set(z.namelist())
        assert len(keys) == len(z.namelist())
        for k in keys:
            assert sha256(z.read(k)).hexdigest() == k
    seen = set()
    for r, g in zip(replies, grades, strict=True):
        assert all(g[k] == v for k, v in r.items() if k not in ("links", "returns"))
        assert g["links"] == len(r["links"])
        assert set(r["returns"]) == set(g["scores"]) == set(METHODS)
        for k, a in r["returns"].items():
            f = g["scores"][k]
            assert f["site"] == [a["left"], a["right"]]
            assert f["exact"] == (f["site"] in g["allowed"])
            assert f["picture"] == a["image"] and f["ink"] == a["ink"]
            seen.add(f["picture"])
    assert seen == keys
    return grades, len(seen)


def panels(data):
    items = {}
    for row in data:
        key = row["corpus"], row["uid"]
        block = items.setdefault(key, {})
        assert row["view"] not in block
        block[row["view"]] = row
    assert len(items) == 1809
    out = {}
    for (collection, _), g in items.items():
        r = next(iter(g.values()))
        assert all(
            all(v[k] == r[k] for k in ("q", "article", "language", "allowed", "flags", "panel"))
            for v in g.values()
        )
        if collection == "mlqa":
            prefix = r["language"]
            groups = ["all", r["panel"]]
            default = "same"
            assert set(g) == ({"same", "across", "forms"} if prefix == "zh" else {"same", "across"})
        else:
            assert collection == "drcd" and set(g) == {"original", "alternate"}
            prefix = "drcd"
            default = "original"
            groups = ["development"] + [name for name, ok in r["flags"].items() if ok]
        for group in groups:
            path = f"{prefix}/{group}/"
            for label, s in g.items():
                out.setdefault(path + label, []).append([s])
                if label != default:
                    dest = "both" if collection == "drcd" else "both-" + label
                    out.setdefault(path + dest, []).append([s, g[default]])
    return out


def resample(rows):
    # Accumulate question numerators and denominators in a distinct reduction.
    articles, group = np.unique([v[0]["article"] for v in rows], return_inverse=True)
    hit = np.array(
        [[all(t["scores"][m]["exact"] for t in pair) for m in METHODS] for pair in rows], dtype=np.int64
    )
    counts = np.bincount(group)
    by = np.zeros((len(articles), len(METHODS)), dtype=np.int64)
    np.add.at(by, group, hit)
    rng = np.random.default_rng(604208)
    parts = []
    for i in range(50):
        sample = rng.integers(0, len(articles), (200, len(articles)))
        weights = np.zeros((200, len(articles)), dtype=np.float64)
        np.add.at(weights, (np.arange(200)[:, None], sample), 1.0)
        parts.append((weights @ by) / (weights @ counts)[:, None])
    draws = np.concatenate(parts)
    focus = METHODS.index("centre")
    bounds = np.quantile(draws[:, focus, None] - draws, [0.025, 0.975], axis=0)
    return hit, bounds, len(articles)


def recount(rows, old):
    hit, bounds, n = resample(rows)
    assert old["articles"] == n and old["n"] == len(rows)
    assert old["links"] == sum(v[0]["links"] for v in rows)
    assert old["none"] == sum(v[0]["links"] == 0 for v in rows)
    maxerr = 0.0
    for j, m in enumerate(METHODS):
        expected = old["arms"][m]
        change = hit[:, METHODS.index("centre")] - hit[:, j]
        assert expected["exact"] == hit[:, j].sum() and expected["gains"] == (change == 1).sum()
        assert expected["losses"] == (change == -1).sum() and expected["centre_delta"] == change.mean()
        maxerr = max(maxerr, max(abs(bounds[:, j] - expected["interval"])))
        for label, field in (("address", "site"), ("ink", "ink"), ("png", "picture")):
            assert expected[label + "_differences"] == sum(
                any(v["scores"][m][field] != v["scores"]["centre"][field] for v in p) for p in rows
            )
        if len(rows[0]) == 2:
            same = np.array([a["scores"][m]["site"] == b["scores"][m]["site"] for a, b in rows])
            assert expected["same_address"] == same.sum()
            assert expected["same_correct_address"] == hit[same, j].sum()
        else:
            assert expected["same_picture_other_site"] == sum(
                p[0]["scores"][m]["collision"] for p in rows
            )
    assert maxerr < 1e-13
    return maxerr


def clock(rows, doc):
    values = cases("times", doc["trace"])
    want = set()
    for lang in ("en", "zh"):
        for r in [
            r
            for r in rows
            if r["language"] == lang and r["panel"] == "current" and r["view"] == "across"
        ][:32]:
            for arm in ("raw", "centre"):
                for i in range(5):
                    want.add((r["ordinal"], arm, lang, i))
    assert len(values) == len(want) == 640 and want == {
        (r["ordinal"], r["mode"], r["language"], r["trial"]) for r in values
    }
    for name, panel in doc["results"].items():
        for m, v in panel["times"].items():
            w = [
                [
                    r["ms"]
                    for r in values
                    if r["mode"] == m and r["trial"] == t and name in ("both", r["language"])
                ]
                for t in range(1, 5)
            ]
            assert v["n"] == np.size(w) and min(np.ravel(w)) > 0
            assert np.allclose(v["ms_by_round"], list(map(math.fsum, w)), rtol=0, atol=1e-8)
            assert abs(v["mean_ms"] - math.fsum(np.ravel(w)) / np.size(w)) < 1e-10
            assert (np.quantile(w, [0.5, 0.95]) == [v["p50_ms"], v["p95_ms"]]).all()
        assert math.isclose(
            panel["relative"], panel["times"]["centre"]["mean_ms"] / panel["times"]["raw"]["mean_ms"]
        )
    return len(values)


def main(result, pin):
    cg = cpu()
    start = perf_counter()
    assert __debug__
    old = check("result", result)
    stamp = check("clock", pin)
    assert stamp["result"] == result and old["seed"] == 604208 and old["reps"] == 10000
    data, images = raw_checks(old)
    split = panels(data)
    assert set(split) == set(old["panels"])
    diff = max(recount(v, old["panels"][k]) for k, v in split.items())
    tests = {}
    for tag in old["checks"]:
        group, m = tag.rsplit("/", 1)
        tests[tag] = old["panels"][group]["arms"][m]["interval"][0] > (
            -0.01 if group.endswith("/same") else 0
        )
    assert tests == old["checks"] and all(tests.values()) == old["passed"]
    times = clock(data, stamp)
    out = HOME / "recount.json"
    assert not out.exists()
    write(
        out,
        dict(
            code=sha(Path(__file__)),
            result=result,
            clock=pin,
            images=images,
            counts=dict(
                pages=len(data),
                outputs=len(data) * len(METHODS),
                intervals=len(split) * len(METHODS),
                timed=times,
            ),
            max_error=float(diff),
            checks=tests,
            cost=receipt(cg, start),
        ),
    )
    print(sha(out), len(data), len(split), images, diff)


if __name__ == "__main__":
    main(*sys.argv[1:])
