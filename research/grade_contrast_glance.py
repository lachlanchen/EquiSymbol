"""Check all intervals and both endpoint factors before reading the reference locations."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from research import contrast_glance as frozen
from research.contrast_glance import run, prior
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read

RESULT = frozen.HOME / "result.json"
LOG = frozen.STORE / "comparison.jsonl.gz"
SEED = 813478
METHODS = ("bounded", "ratio")


def independent(a, b):
    n, w = a.shape
    x = a.astype("f8")
    y = b.astype("f8")
    v = np.arange(n).reshape(-1, 1) + np.arange(w) < n
    assert np.isfinite(x[v]).all() and np.isfinite(y[v]).all()
    assert np.isneginf(x[~v]).all() and np.isneginf(y[~v]).all()
    # Work directly in probability space with rectangular zero padding.
    p = np.exp(x - x.max())
    q = np.exp(y - y.max())
    p /= p.sum()
    q /= q.sum()
    assert (p[v] > 0).all() and (q[v] > 0).all()
    result = {}
    for name, scores in (
        ("bounded", np.divide(p * p, p + q, where=v, out=np.zeros_like(p))),
        ("ratio", np.divide(p * p, q, where=v, out=np.zeros_like(p))),
    ):
        k = int(scores.argmax())
        i, j = divmod(k, w)
        u = scores.sum()
        m = scores / u
        assert np.isfinite(u) and u > 0
        second = np.partition(m.ravel(), m.size - 2)[-2] if m.size > 1 else 0.0
        result[name] = (i, i + j + 1, float(m.max()), float(second))
        if name == "bounded":
            result["tv"] = float(np.abs(m - p).sum()) / 2
            result["normalizer"] = float(u)
    ordered = np.sort(p.ravel())[::-1][:2]
    gap = ordered[0] ** 2 - (1 + ordered[0]) * (ordered[1] if len(ordered) > 1 else 0.0)
    result["certified"] = bool(gap > 32 * np.finfo(float).eps)
    result["triangular"] = float((np.square(p[v] - q[v]) / (p[v] + q[v])).sum())
    return result


def validated(pin):
    if not __debug__ or not pin or sha(frozen.BIND) != pin:
        raise ValueError("Uncertified release")
    register = read(frozen.BIND)
    assert register["design"] == frozen.PLAN and register["original"] == frozen.HISTORICAL
    assert register["bindings"] == {p: sha(Path(p)) for p in frozen.SOURCES}
    assert sha(frozen.IMAGES) == register["pictures"]
    original = frozen.sources()
    _, joint = run.lexicon()
    played = list(load_rows(frozen.LEDGER, register["ledger"]))
    seen = set()
    counted = Counter()
    drift = 0.0
    with ZipFile(frozen.IMAGES) as archive:
        for item, (base, nets, bands), (facts, page) in zip(
            played, frozen.bands(original), frozen.pages(joint), strict=True
        ):
            assert facts == {k: item[k] for k in facts} == {k: base[k] for k in facts}
            assert set(nets) == set(item["diagnostics"])
            assert set(item["arms"]) == {k + "-" + t for k in nets for t in METHODS}
            for k in nets:
                check = independent(bands[k], bands[k + "-erased"])
                counted["charts"] += 1
                counted["matrix_cells"] += 2 * bands[k].size
                for field, value in item["diagnostics"][k].items():
                    drift = max(drift, abs(value - check[field]))
                for kind in METHODS:
                    v = item["arms"][k + "-" + kind]
                    left, r, u, v2 = check[kind]
                    assert (left, r) == (v["left"], v["right"])
                    drift = max(drift, abs(u - v["probability"]), abs(v2 - v["runner_up"]))
                    assert v["anonymous"] == list(range(r - left)) and v["stop"] == "edge"
                    raw = archive.read(v["rgba"])
                    assert sha256(raw).hexdigest() == v["rgba"]
                    f = prior.picture(raw)
                    assert f == run.transfer.readback(page, v) and f.fingerprint == v["sha256"]
                    counted["cells"] += len(f)
                    seen.add(v["rgba"])
            counted["questions"] += 1
        assert seen == set(archive.namelist()) and len(seen) == len(archive.namelist())
    counted["unique"] = len(seen)
    assert counted == register["counts"] and drift < 1e-11
    print("cross-check", counted, drift, flush=True)
    return original, joint, played, dict(counts=counted, worst=drift)


def score(original, joint, played):
    assert sha(prior.RESULT) == frozen.ORIGINAL
    old = read(prior.RESULT)
    assert old["freeze"] == frozen.HISTORICAL
    saved = defaultdict(dict)
    for row in load_rows(prior.LEDGER, old["evidence"]):
        saved[row["section"]][row["index"]] = row
    sets = defaultdict(list)
    joined = defaultdict(list)
    events = iter(played)
    for row in original:
        section = row["section"]
        if section == "transfer":
            continue
        if row["view"] == "mixed":
            detail = next(events)
            assert detail["index"] == row["index"] and detail["section"] == section
            sets[section].append(row | dict(arms=row["arms"] | detail["arms"]))
            joined[section].append(detail)
        else:
            assert section == "primary"
            sets[section].append(dict(row, arms={}))
    assert next(events, None) is None
    pooled = []
    for key, operation in [
        ("primary", lambda r: prior.primary.apply(r, joint)),
        ("new", prior.fresh),
        ("additional", prior.additional),
    ]:
        ratings = [g for g in operation(sets[key]) if g.get("view", "mixed") == "mixed"]
        for detail, new in zip(joined[key], ratings, strict=True):
            old = saved[key][detail["index"]]
            assert all(new[k] == old[k] for k in ("index", "slot", "doc", "lang"))
            counts = {}
            for k in detail["diagnostics"]:
                for suffix in ("", "-erased", "-bounded", "-ratio"):
                    name = k + suffix
                    counts[name] = int(new["arms"][name]["exact"])
                    if name in old["arms"]:
                        assert counts[name] == int(old["arms"][name]["exact"])
            pooled.append(
                dict(
                    scope=key,
                    lang=new["lang"],
                    index=detail["index"],
                    doc=new["doc"],
                    slot=new["slot"],
                    scores=counts,
                )
            )
    assert len(pooled) == frozen.N
    return pooled


def interval(a, b, draws, ids):
    if a.ndim == 2:
        d = (a - b).mean(axis=1)
    else:
        d = a - b
    spread = d[draws].mean(axis=1)
    lo, hi = np.quantile(spread, [0.025, 0.975])
    gains = np.flatnonzero((a > b).ravel())
    losses = np.flatnonzero((b > a).ravel())
    return dict(
        delta=float(d.mean()),
        bounds=[float(lo), float(hi)],
        gain=len(gains),
        loss=len(losses),
        first_gain=ids[gains[0]] if len(gains) else None,
        first_loss=ids[losses[0]] if len(losses) else None,
    )


def summarize(rows, width):
    n = len(rows) // width
    assert len(rows) == n * width and len({r["doc"] for r, _ in rows}) == n
    for i, (x, y) in enumerate(rows):
        assert (
            x["index"] == y["index"]
            and x["doc"] == rows[i - i % width][0]["doc"]
            and x["slot"] == i % width
        )
    ids = [x["index"] for x, _ in rows]
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(10000, n))
    result = dict(questions=len(ids), articles=n, arms={}, comparisons={}, certificates={})
    for k in rows[0][1]["diagnostics"]:
        vals = {}
        diagnostics = [y["diagnostics"][k] for _, y in rows]
        tv = np.array([r["tv"] for r in diagnostics])
        result["certificates"][k] = dict(
            saved=sum(int(r["certified"]) for r in diagnostics),
            intact_weight=float(np.mean([r["normalizer"] for r in diagnostics])),
            max_distance=float(tv.max()),
            location=ids[tv.argmax()],
            mean_distance=float(tv.mean()),
        )
        for tag in ("", "-erased", "-bounded", "-ratio"):
            name = k + tag
            vals[name] = v = np.array([x["scores"][name] for x, _ in rows], dtype="i2").reshape(n, width)
            result["arms"][name] = dict(
                exact=int(v.sum()), both=int(v.all(1).sum()) if width == 2 else None
            )
        for a, b in [("-bounded", ""), ("-ratio", ""), ("-bounded", "-ratio"), ("-bounded", "-erased")]:
            lhs, rhs = vals[k + a], vals[k + b]
            result["comparisons"][k + a + "/" + k + b] = dict(
                single=interval(lhs, rhs, draws, ids),
                both=interval(lhs.all(1).astype(int), rhs.all(1).astype(int), draws, ids[::width])
                if width == 2
                else None,
            )
    return result


def analysis(grades, requests):
    by = defaultdict(lambda: defaultdict(list))
    for a, b in zip(grades, requests, strict=True):
        assert a["index"] == b["index"] and a["scope"] == b["section"]
        by[a["scope"]][a["lang"]].append((a, b))
    rows = {
        s: {k: summarize(group, 1 if s == "new" else 2) for k, group in v.items()} for s, v in by.items()
    }
    gates = {}
    for lang in ("en", "zh"):
        left = rows["new"][lang]["comparisons"]["shift-bounded/shift"]["single"]["bounds"][0]
        both = rows["primary"][lang]["comparisons"]["shift-bounded/shift"]["both"]
        gates[lang] = dict(improve=left > 0, retain=both["gain"] >= both["loss"])
    assert (
        rows["new"]["en"]["arms"]["shift"]["exact"] == 109
        and rows["new"]["zh"]["arms"]["shift"]["exact"] == 14
    )
    return dict(
        panels=rows,
        decision=dict(per_language=gates, pass_all=all(all(v.values()) for v in gates.values())),
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if RESULT.exists() or LOG.exists():
        raise ValueError("Sealed")
    original, joint, played, recount = validated(pin)
    labels = score(original, joint, played)
    summary = analysis(labels, played)
    assert sha(frozen.BIND) == pin and sha(frozen.LEDGER) == read(frozen.BIND)["ledger"]
    digest = save_rows(LOG, labels)
    cost = receipt(cg, t)
    assert cost["seconds"] < 1800 and cost["swap_bytes"] == 0
    write(
        RESULT,
        dict(
            script=sha(Path(__file__)),
            design=frozen.PLAN,
            freeze=pin,
            reference=frozen.ORIGINAL,
            verified=recount,
            ledger=digest,
            seed=SEED,
            replicates=10000,
            cost=cost,
            **summary,
        ),
    )
    print(sha(RESULT), summary["decision"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
