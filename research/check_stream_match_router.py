"""Recount on raw temporal addresses and exact physical glyphs, independently of grade positions."""

from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
import sys
import struct
import time

import numpy as np

from radial.stream_codec import V, END
from research import emit_stream_match_router as emit
from research import grade_stream_match_router as s
from research import prepare_stream_visual_match as panel
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows

OUT = emit.PUB / "verification.json"
METHODS = ("original", "practice", "brush", "calibrated", "joint", "equal", "router")


def sample(groups, x):
    names = sorted(set(groups))
    index = {k: i for i, k in enumerate(names)}
    ids = [index[g] for g in groups]
    diffs = np.stack([np.bincount(ids, weights=x[:, -1] - x[:, i]) for i in range(6)], axis=1)
    n = len(names)
    gen = np.random.default_rng(841402)
    draws = gen.integers(n, size=(10000, n))
    table = np.array([np.bincount(t, minlength=n) for t in draws])
    return np.percentile((table @ diffs) / (table @ np.bincount(ids))[:, None], [2.5, 97.5], axis=0).T


def inputs(manifest, cohort):
    return [load_rows(emit.file(cohort, k), manifest["outputs"][cohort][k]["sha256"]) for k in METHODS]


def route_stats(data, record):
    a = np.array([r["brush"] for r in data])
    u = np.array([r["null"] for r in data])
    choices = np.array([r["preferred"] for r in data])
    assert np.array_equal((choices == -1).sum(0), record["null_wins"])
    assert np.count_nonzero(choices[:, 0] != choices[:, 1]) == record["disagree"]
    assert np.allclose(u.sum(0) / len(a), record["null"], atol=1e-12, rtol=0)
    assert abs(float(a.sum() / len(a)) - record["brush"]) < 1e-12 and record["n"] == len(a)
    assert sum(v["images"] == 1 for v in data) == record["no_previous"]
    for d in data:
        p, q, m = d["preferred"]
        if p == q:
            assert p == m
        if d["images"] == 1:
            assert (p, q, m) == (-1, -1, -1) and min(d["null"]) > 0.999999


def primary(manifest, doc, ledger):
    # Locate the requested recording in actual page order. In particular, the shifted
    # and rotated cases do not have the same desired answer or local discrete slot.
    letters, order = emit.prior.library(doc)
    prompts = load_rows(panel.CASES, doc["prompts"])
    tables = list(load_rows(panel.TABLES, doc["tables"]))
    pages = load_rows(emit.REQUESTS, manifest["requests"])
    acts = inputs(manifest, "pairs")
    cases = defaultdict(list)
    pixels = defaultdict(int)
    for i, (query, bound, *outputs) in enumerate(zip(prompts, pages, *acts, strict=True)):
        z = next(ledger)
        assert query["id"] == bound["id"] == z["id"] == i
        g, rem = divmod(i, 32)
        j, h = divmod(rem, 4)
        t = tables[g]
        rows = t["rows"]
        lookup = rows[j]
        assert query["query"] == lookup[0 if h == 3 else 1]
        pos = next(k for k, (key, _) in enumerate(query["pairs"]) if key == lookup[0])
        expected = query["pairs"][pos][1]
        assert expected == rows[j - int(h == 1)][2]
        p = bound["objects"].index(order[expected])
        assert p == 2 * pos + 1 and z["cohort"] == t["cohort"] and z["table"] == g and z["row"] == j
        glyph = letters[order[expected]]
        address = sha256(struct.pack("<II", glyph.width, glyph.height) + glyph.rgba).digest()
        fingerprint = sha256(b"folio/1" + address).hexdigest()
        hits = []
        for k, r in zip(METHODS, outputs, strict=True):
            own = z["values"][k]
            good = r["actions"] == [V + p, END]
            assert r["id"] == i and own["success"] == good == (
                r["stop"] == "eos" and own["surface"] == fingerprint
            )
            if k in METHODS[-2:]:
                assert own["attention"] == r["attention"] and r["attention"]["images"] == 17
            if good:
                pixels[k] += glyph.width * glyph.height
            hits.append(int(good))
        group = t["name"] if t["cohort"] == "alphabet" else g
        cases[t["cohort"]].append((group, hits, outputs[-1]["attention"]))
    assert i + 1 == doc["cases"]
    return cases, pixels


def reading(manifest, h, ledger):
    _, base = emit.regression(h)
    planned = {r["id"] for r in base}
    old = emit.previous.previous
    truth = {r["id"]: r for r in load_rows(old.ROWS, read(old.RESULT)["rows"]) if r["id"] in planned}
    cases = []
    for i, (p, *obs) in enumerate(zip(base, *inputs(manifest, "reading"), strict=True)):
        g = truth[p["id"]]
        row = next(ledger)
        assert row["cluster"] == g["cluster"] and row["old"] == p["id"] and row["id"] == i
        hit = []
        for k, r in zip(METHODS, obs, strict=True):
            score = row["values"][k]
            success = r["actions"][-1:] == [END] and score["surface"] == g["target"]
            assert success == score["success"] and r["id"] == i
            if k in METHODS[-2:]:
                assert r["attention"] == score["attention"]
            hit.append(int(success))
        cases.append((g["cluster"], hit, obs[-1]["attention"]))
    assert i + 1 == 800 and not list(ledger)
    return cases


def main(pin, freeze):
    cg = panel.cpu()
    start = time.perf_counter()
    assert __debug__ and not OUT.exists() and sha(s.RESULT) == pin
    result = read(s.RESULT)
    assert result["freeze"] == freeze and result["code"] == sha(s.__file__)
    manifest, h, doc = emit.frozen(freeze)
    grades = load_rows(s.LEDGER, result["ledger"])
    data, pixels = primary(manifest, doc, grades)
    data["reading"] = reading(manifest, h, grades)
    errors = []
    for kind, rows in data.items():
        record = result["panels"][kind]
        g, y, q = zip(*rows)
        scores = np.array(y, dtype=int)
        if kind != "reading":
            g = g[::4]
            scores = scores.reshape(-1, 4, 7)
            for j, arm in enumerate(["second", "shift", "rotate", "exact", "all_three"]):
                v = scores[:, j] if j < 4 else scores[:, :3].prod(1)
                assert dict(zip(METHODS, v.sum(0), strict=True)) == record["correct"][arm]
                if j < 4:
                    route_stats(q[j::4], record["attention"][arm])
            scores = scores[:, 0]
        else:
            route_stats(q, record["attention"])
            assert dict(zip(METHODS, scores.sum(0), strict=True)) == record["correct"]
        intervals = sample(g, scores)
        for j, k in enumerate(METHODS[:-1]):
            z = record["router_minus"][k]
            errors.append(float(np.max(np.abs(intervals[j] - z["interval"]))))
            diff = scores[:, -1] - scores[:, j]
            assert z["n"] == len(g) and z["clusters"] == len(set(g))
            assert z["gains"] == np.count_nonzero(diff > 0) and z["losses"] == np.count_nonzero(diff < 0)
            assert z["average"] == diff.mean()
    assert max(errors) < 1e-13 and time.perf_counter() - start < 3600
    write(
        OUT,
        dict(
            freeze=freeze,
            result=pin,
            calls=sum(map(len, data.values())) * len(METHODS),
            n_intervals=len(errors),
            worst=max(errors),
            physical=pixels,
            resources=panel.receipt(cg, start),
            code=sha(__file__),
        ),
    )
    print(sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
