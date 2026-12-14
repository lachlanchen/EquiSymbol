"""Grade a sealed incomplete gallery. Replay each unlabelled answer and every rank comparison."""

from __future__ import annotations

from collections import Counter
from itertools import product
import sys
from time import perf_counter

import numpy as np

from radial.stream_factor_code import Factors
from research import emit_missing_strokes as optical
from research import return_missing_strokes as answer
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write

RELEASE = optical.ROOT / "result.json"
OUT = optical.ROOT / "outcomes.jsonl.gz"
SEED = 20270201
REFERENCE = 801
VIEWS = ("original", "light")
LEVELS = {1: 1, 2: 4, 5: 18}
METHODS = {"forced": ("forced", None)}
METHODS.update({f"{k}-{p}": (k, p) for k, p in product(("ratio", "cosine"), LEVELS)})


def masks():
    sample = read(optical.ROOT / "draw.json")
    assert sha(optical.ROOT / "draw.json") == answer.PIN
    ids = np.arange(1456)
    for i, offset in enumerate(sample["random_offsets"]):
        j = i + offset
        ids[[i, j]] = ids[[j, i]]
    assert set(ids) == set(range(1456)) and len(sample["random_offsets"]) == 808
    return dict(
        present=list(range(REFERENCE)),
        calibration=sorted((ids[:808] + REFERENCE).tolist()),
        missing=sorted((ids[808:] + REFERENCE).tolist()),
    )


def strength(p, rule):
    if rule == "cosine":
        return p.cosine
    if rule != "ratio":
        raise ValueError("Unexpected score")
    d = max(1.0 - p.cosine, 1 / 1048576)
    return p.lead / (d + p.lead)


def reconstruct(bank, q, obs, arm, key, report, subset):
    style, pct = METHODS[key]
    cut = None
    assert report["rule"] == style
    if style != "forced":
        values = [max(strength(obs[v][i], style) for v in VIEWS) for i in subset]
        cut = sorted(values)[-LEVELS[pct]]
        assert sum(a > cut for a in values) < LEVELS[pct]
    assert cut == report["threshold"]
    got = {}
    for v in VIEWS:
        r = report["planes"][v]
        path = answer.FILES / f"{arm}-{key}-{v}"
        packet = path.with_suffix(".bin")
        assert sha(packet) == r["packet"] and packet.stat().st_size == r["packet_bytes"]
        assert bank.fingerprint == r["bank"] and q[v].fingerprint == r["query"]
        ids = Factors(REFERENCE + 1).recover(packet.read_bytes())
        assert not any(a or b for a, b in ids.errors)
        img = optical.source.unpack(path.with_suffix(".zip"), r["single_view_frames"])
        assert len(img) == len(q[v]) == len(ids.ids) == optical.N
        for i, (p, a, g) in enumerate(zip(obs[v], ids.ids, img.cells, strict=True)):
            use = style == "forced" or (strength(p, style) > cut and p.lead != 0)
            assert a == (p.index if use else REFERENCE) and p.index < REFERENCE
            expected = bank.cells[a] if use else q[v].cells[i]
            assert g == expected.anonymous()
        got[v] = ids.ids
    return got


def event(i, chosen):
    if chosen == REFERENCE:
        return "keep"
    if chosen == i:
        return "hit"
    return "wrong"


def rates(rows, ids):
    pairs = [rows[i] for i in ids]
    examples = {}

    def key(r):
        return "-".join(r)

    for i, r in zip(ids, pairs, strict=True):
        label = (
            "success" if r == ("hit", "hit") or (i >= REFERENCE and r == ("keep", "keep")) else "failure"
        )
        examples.setdefault(label, i)
        if "wrong" in r:
            examples.setdefault("wrong", i)
    return dict(
        n=len(pairs),
        first=examples,
        by_view={v: dict(Counter(x[j] for x in pairs)) for j, v in enumerate(VIEWS)},
        outcomes=dict(Counter(key(x) for x in pairs)),
        both_hit=sum(x == ("hit", "hit") for x in pairs),
        one_hit=sum(x.count("hit") == 1 for x in pairs),
        any_wrong=sum("wrong" in x for x in pairs),
        both_keep=sum(x == ("keep", "keep") for x in pairs),
    )


def contrast(trial, control):
    assert len(trial) == len(control) == REFERENCE
    rng = np.random.Generator(np.random.PCG64(SEED))
    effect = np.asarray(trial, dtype=np.int64) - np.asarray(control, dtype=np.int64)
    values = np.concatenate(
        [effect[rng.integers(REFERENCE, size=(250, REFERENCE))].mean(1) for _ in range(40)]
    )
    return dict(
        gains=int(sum(effect == 1)),
        losses=int(sum(effect == -1)),
        difference=float(effect.mean()),
        interval=np.quantile(values, [0.025, 0.975]).tolist(),
    )


def decision(p, m):
    checks = dict(
        absent=m["any_wrong"] * 100 <= m["n"] * 2,
        correct=p["both_hit"] * 100 >= p["n"] * 80,
        wrong=p["any_wrong"] * 100 <= p["n"],
    )
    return dict(checks=checks, passed=all(checks.values()))


def main(pin):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or sha(answer.FREEZE) != pin or OUT.exists() or RELEASE.exists():
        raise ValueError("Observe once on sealed replies")
    r = read(answer.FREEZE)
    assert r["bindings"] == answer.bindings() and r["draw"] == answer.PIN
    assert r["bound"] == answer.BOUND and r["design"] == optical.PLAN
    assert r["outputs"] == 94794 and r["rows"] == optical.N
    bank, q, obs = optical.paired(r["optics"])
    assert len(bank) == REFERENCE and len(obs) == 3
    groups = masks()
    title = {i: k for k, items in groups.items() for i in items}
    assert len(title) == optical.N
    rows = [
        dict(
            index=i,
            group=title[i],
            goal=bank.cells[i].digest if i < REFERENCE else None,
            queries=[q[v].cells[i].digest for v in VIEWS],
            arms={},
        )
        for i in range(optical.N)
    ]
    methods = {}
    vectors = {}
    limits = {}
    passed = {}
    for arm, data in obs.items():
        assert set(METHODS) == set(r["methods"][arm])
        performance = {}
        for key, (rule, pct) in METHODS.items():
            rec = r["methods"][arm][key]
            ids = reconstruct(bank, q, data, arm, key, rec, groups["calibration"])
            events = []
            for i, item in enumerate(rows):
                decisions = tuple(ids[v][i] for v in VIEWS)
                events.append(tuple(event(i, p) for p in decisions))
                item["arms"].setdefault(arm, {})[key] = decisions
            performance[key] = {group: rates(events, index) for group, index in groups.items()}
            if key == "ratio-2":
                vectors[arm] = [a == ("hit", "hit") for a in events[:REFERENCE]]
            if rule != "forced":
                failure = performance[key]["missing"]["any_wrong"]
                limits[arm + "-" + key] = failure <= 648 * pct // 100
        methods[arm] = performance
        p = performance["ratio-2"]
        passed[arm] = decision(p["present"], p["missing"])
    assert len(limits) == 18
    pairs = {k: contrast(vectors["small"], vectors[k]) for k in ("large", "raw")}
    competitive = bool(
        passed["small"]["passed"]
        and pairs["large"]["interval"][0] > -0.02
        and pairs["raw"]["interval"][0] > 0
    )
    result = dict(
        freeze=pin,
        script=sha(__file__),
        order=VIEWS,
        methods=methods,
        row_sha256=save_rows(OUT, rows),
        primary="ratio-2",
        passed=passed,
        competitive=competitive,
        contrasts=pairs,
        seed=SEED,
        draws=10000,
        limits=limits,
        all_bounds_observed=all(limits.values()),
        replay=dict(plane_count=42, verified_positions=r["outputs"]),
        cost=receipt(cg, t),
    )
    assert not result["cost"]["swap_bytes"] and result["cost"]["seconds"] < 2400
    write(RELEASE, result)
    print(sha(RELEASE), competitive, passed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
