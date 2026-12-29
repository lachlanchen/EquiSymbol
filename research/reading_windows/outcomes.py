"""Grade emitted proposals separately from the decision to show them."""

from collections import Counter, defaultdict

import numpy as np

DRAWS = 10000
SEED = 30261230
KEYS = (
    "proposals",
    "offered",
    "right",
    "declined",
    "pairs",
    "failed",
    "located",
    "locations",
    "empty",
    "capped",
    "seconds",
    "both_location",
    "multiple",
    "multi_views",
)
NAMES = ("frozen", "local", "joint", "general")


def spelling(x):
    return "".join(x.split()) if x else ""


def result(arm, row, passage, sites, positions):
    large = arm == "general"
    missing = bool(row["failure"])
    if large:
        record = row.get("record", {})
        assert not missing or not record
        cap = record.get("stop") == "cap"
        ok = bool(record.get("valid") and not missing and not cap)
        text = record.get("text")
        declined = bool(ok and text.strip() == "?")
        offered = ok and not declined
        visible = False
    else:
        cap = False
        ok = not missing
        offered = ok and row["released"]
        declined = ok and not row["released"]
        text = row.get("spelling")
        if ok and sites:
            if row["view"] == "typed":
                visible = (row["left"], row["right"]) in map(tuple, sites)
            else:
                ids = positions.covered(row["boxes"])
                visible = bool(ids) and any(
                    ids == set(range(i, j)) & positions.visible for i, j in sites
                )
        else:
            visible = False
    exact = bool(
        ok
        and not (large and declined)
        and spelling(text)
        and any(spelling(text) == spelling(passage[i:j]) for i, j in sites)
    )
    return dict(
        ok=ok,
        failure=missing,
        offered=offered,
        declined=declined,
        exact=exact,
        location=visible,
        cap=cap,
        seconds=row["elapsed"],
        windows=len(row.get("rows", [])),
    )


def group(rows, arm):
    result = defaultdict(dict)
    for r in rows:
        item = result[r["group"]]
        assert r["absent"] not in item
        item[r["absent"]] = r["readings"][arm]
    return result


def tallies(p, n):
    yes = p["offered"] and p["exact"]
    here = p["offered"] and p["location"]
    no = n["declined"]
    return [
        p["exact"],
        int(p["offered"]) + n["offered"],
        yes,
        no,
        yes and no,
        int(p["failure"]) + n["failure"],
        here,
        p["location"],
        int(not p["ok"]) + int(not n["ok"]),
        int(p["cap"]) + n["cap"],
        p["seconds"] + n["seconds"],
        here and no,
        int(p["windows"] > 1) + int(n["windows"] > 1),
        p["windows"] + n["windows"],
    ]


def draws(n):
    g = np.random.Generator(np.random.PCG64(SEED))
    at = g.integers(0, n, size=(DRAWS, n))
    z = np.zeros((DRAWS + 1, n), np.float64)
    z[0] = 1
    np.add.at(z[1:], (np.arange(DRAWS)[:, None], at), 1.0)
    return z


def summary(v):
    assert np.isfinite(v).all()
    return dict(value=float(v[0]), interval=np.quantile(v[1:], [0.025, 0.975]).tolist())


def report(rows, *, control=True):
    arms = NAMES if control else NAMES[:-1]
    n = len(rows) // 2
    if not n:
        return None
    ordered = sorted({r["group"] for r in rows})
    assert len(ordered) == n and len(rows) == 2 * n
    results = {}
    status = {}
    tables = {}
    weights = draws(n)
    for arm in arms:
        pairs = group(rows, arm)
        counts = np.asarray(
            [tallies(pairs[k][False], pairs[k][True]) for k in ordered], float
        )
        tables[arm] = counts
        u = dict(zip(KEYS, (weights @ counts).T, strict=True))
        x = u["right"] / n
        y = u["declined"] / n
        m = dict(
            answer=x,
            refusal=y,
            balanced=(x + y) / 2,
            joint=u["pairs"] / n,
            offer=u["offered"] / (2 * n),
            elapsed=u["seconds"],
        )
        status[arm] = m
        score = dict(
            totals={
                k: (float(v[0]) if k == "seconds" else int(v[0])) for k, v in u.items()
            },
            **{k: summary(v) for k, v in m.items()},
        )
        score["median_ms"] = 1000 * float(
            np.median([r["readings"][arm]["seconds"] for r in rows])
        )
        score["right_when_returned"] = (
            float(u["right"][0] / u["offered"][0]) if u["offered"][0] else None
        )
        if arm != "general":
            score.update(
                location=summary(u["located"] / n),
                location_pair=summary(u["both_location"] / n),
                retention=float(u["right"][0] / u["proposals"][0])
                if u["proposals"][0]
                else None,
                location_if_offered=float(u["located"][0] / u["offered"][0])
                if u["offered"][0]
                else None,
            )
        results[arm] = score
    diff = {}
    for arm in ("joint", "local", "frozen"):
        for other in arms:
            if (
                arm == other
                or (other == "joint" and arm != "joint")
                or (other == "local" and arm == "frozen")
            ):
                continue
            a = status[arm]
            b = status[other]
            d = {
                name: summary(a[name] - b[name])
                for name in ("balanced", "answer", "refusal", "joint")
            }
            d["speed"] = summary(b["elapsed"] / a["elapsed"])
            for item, col in (("answer", 2), ("refusal", 3), ("joint", 4)):
                r = tables[arm][:, col] - tables[other][:, col]
                d[item]["gains"] = int((r > 0).sum())
                d[item]["losses"] = int((r < 0).sum())
            diff[arm + "-" + other] = d
    return dict(n=n, methods=results, paired=diff)


def group_status(rows, second):
    out = {}
    for lang in ("en", "zh"):
        langset = [r for r in rows if r["language"] == lang]
        block = {}
        for view in sorted({r["view"] for r in langset}):
            subset = [r for r in langset if r["view"] == view]
            decisions = report(subset, control=view == "clean")
            if second:
                both = defaultdict(list)
                for r in subset:
                    both[r["group"]].append(r["nominal"] > 1)
                full = {k for k, v in both.items() if all(v)}
                part = {k for k, v in both.items() if any(v)}
                decisions["multiple"] = report(
                    [r for r in subset if r["group"] in full], control=view == "clean"
                )
                decisions["part"] = len(part - full)
                decisions["single"] = report(
                    [r for r in subset if r["group"] not in part],
                    control=view == "clean",
                )
            block[view] = decisions
        out[lang] = block
    return out


def passes(d):
    return bool(
        d["balanced"]["value"] > 0.5
        and d["retention"] is not None
        and d["retention"] >= 0.75
        and d["refusal"]["value"] >= 0.25
        and d["answer"]["value"] >= 0.25
    )


def speedgate(d):
    return bool(
        d["speed"]["interval"][0] >= 100
        and all(d[k]["interval"][0] > -0.05 for k in ("balanced", "answer", "refusal"))
    )


def action(panels, timing):
    clean = {k: d["clean"] for k, d in panels.items()}
    out = {}
    for arm in ("joint", "local", "frozen"):
        eligible = {k: passes(d["methods"][arm]) for k, d in clean.items()}
        threshold = {
            k: {
                language: speedgate(r["clean"]["paired"][arm + "-general"])
                for language, r in source.items()
            }
            for k, source in (("new", panels), ("earlier", timing))
        }
        out[arm] = dict(
            release=eligible,
            both=all(eligible.values()),
            speed=threshold,
            hundred={k: all(d.values()) for k, d in threshold.items()},
        )
    tests = {
        k: d["paired"]["joint-frozen"]["balanced"]["interval"][0] > 0
        for k, d in clean.items()
    }
    multi = clean["en"]["multiple"]
    tests["long_en"] = bool(
        multi and multi["paired"]["joint-local"]["balanced"]["interval"][0] > 0
    )
    tests["local_zh"] = (
        clean["zh"]["paired"]["joint-local"]["balanced"]["interval"][0] > -0.05
    )
    return dict(
        competition=all(tests.values()),
        tests=tests,
        systems=out,
        optional=out["joint"]["both"],
    )


def old_summary(rows):
    panels = {}
    for scope in sorted({(r["domain"], r["view"]) for r in rows}):
        values = [x for x in rows if (x["domain"], x["view"]) == scope]
        denom = Counter(negative=0, positive=0)
        for x in values:
            denom["negative" if x["absent"] else "positive"] += 1
        assert min(denom.values()) > 0
        variants = {}
        for arm in NAMES[:-1]:
            sums = Counter()
            for x in values:
                r = x["readings"][arm]
                sums["proposed"] += int(r["exact"])
                sums["shown"] += int(r["offered"])
                sums["right"] += int(r["exact"] and r["offered"])
                sums["located"] += int(r["location"] and r["offered"])
                sums["available"] += int(r["location"])
                sums["refused"] += int(x["absent"] and r["declined"])
                sums["failed"] += int(r["failure"])
                sums["seconds"] += r["seconds"]
            sums["balanced"] = (
                sums["right"] / denom["positive"] + sums["refused"] / denom["negative"]
            ) / 2
            variants[arm] = dict(sums)
        panels["/".join(scope)] = dict(total=len(values), sizes=denom, methods=variants)
    return panels
