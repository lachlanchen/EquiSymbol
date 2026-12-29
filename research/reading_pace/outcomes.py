"""Correctness on all pairs and the time required for the delivered reply."""

from collections import defaultdict
import sys
import numpy as np
from research.press_test import grade, review as replay
from . import study as s, seal
from .study import c


def pair(draws, lhs, rhs, ratio):
    assert len(lhs) == len(rhs) == 96
    if ratio:
        assert np.all(rhs > 0)
        pooled = lhs.sum() / rhs.sum()
        boot = lhs[draws].sum(1) / rhs[draws].sum(1)
    else:
        pooled = np.mean(lhs - rhs)
        boot = (lhs - rhs)[draws].mean(1)
    return dict(mean=float(pooled), interval=np.quantile(boot, [0.025, 0.975]).tolist())


def arrays(rows):
    return {
        k: np.array([r[k] for r in rows]).reshape(96, 2)
        for k in ("hit", "full", "core")
    }


def collect(q, run):
    scores = q.read("result", run["meta"]["old_result"])
    previous = q.read("seal", scores["seal"])
    writer = q.read("write", previous["write"])
    data, rows = q.inputs(s.PRIOR)
    layout = q.records(data, "answers.gz")
    source = {p["id"]: p for a in c.read(q.DEV)["data"] for p in a["paragraphs"]}
    items = {}
    orders = []
    for page, key in zip(rows, layout, strict=True):
        entry = source[page["id"]]
        assert entry["context"] == page["passage"]
        for ask, annotation in zip(page["questions"], key["questions"], strict=True):
            original = next(r for r in entry["qas"] if r["id"] == ask["id"])
            assert ask["q"] == annotation["q"] == original["question"]
            label = original["answers"][0]
            a = label["answer_start"]
            ab = a, a + len(label["text"])
            assert page["passage"][slice(*ab)] == label["text"]
            for view in s.FORMS:
                grid = key["areas"][view]
                items[ask["id"], view] = (
                    page,
                    annotation,
                    grid,
                    original,
                    replay.Page(grid),
                    ab,
                )
            orders.append(ask["id"])
    assert len(orders) == len(set(orders)) == 192
    seen = defaultdict(lambda: defaultdict(list))

    def add(r, method):
        view = r["form"]
        data = items[r["question"], view]
        p, gold, advance, original, grid, ab = data
        assert r["id"] == p["id"]
        g = grade.gloss(p["passage"], advance, gold, r)
        hit, first, f, _ = replay.inspect(original, r, p["passage"], grid, ab)
        assert g["hit"] == hit and first == g["first"] and abs(f - g["ordered"]) < 1e-12
        seen[(method, view)][r["question"]].append(
            dict(
                hit=hit,
                core=r["seconds"],
                full=r["seconds"] + r["frame"],
                model=r.get("model"),
                delivery=r.get("delivery"),
                complete=r["complete"],
                lap=r.get("lap", 0),
            )
        )

    for r in q.records(writer, "ink.gz"):
        add(r, "ink")
    for r in seal.responses(run):
        add(r, r["arm"] + "/" + r["method"])
    groups = {}
    summaries = {}
    for (method, view), entries in seen.items():
        assert len(entries) == len(orders)
        count = 1 if method == "ink" else s.REPEAT
        times = []
        outcomes = []
        for request in orders:
            cases = entries[request]
            assert [v["lap"] for v in cases] == list(range(count))
            times.extend(cases)
            # A change between repeats earns credit only when every call succeeds.
            outcomes.append(
                dict(
                    hit=min(row["hit"] for row in cases),
                    **{
                        k: sum(row[k] for row in cases) / count
                        for k in ("core", "full")
                    },
                )
            )
        values = arrays(outcomes)
        groups[method, view] = values
        both = int(values["hit"].min(1).sum())
        if method == "ink":
            assert both == scores["summary"]["ink/" + view]["hit_pairs"]
        seconds = {}
        for k in ("full", "core", "model", "delivery"):
            x = [r[k] for r in times if r[k] is not None]
            if x:
                seconds[k] = dict(
                    n=len(x),
                    total=sum(x),
                    median=float(np.median(x)),
                    p95=float(np.quantile(x, 0.95)),
                )
        summaries[method + "/" + view] = dict(
            n=len(times),
            complete=sum(t["complete"] for t in times),
            both=both,
            hits=int(values["hit"].sum()),
            seconds=seconds,
        )
    return groups, summaries


def contrasts(groups, original):
    draws = np.random.default_rng(s.SEED).integers(0, 96, (10000, 96))
    out = {}
    for arm in original["meta"]["weights"]:
        for form in s.FORMS:
            name = arm + "/" + form
            item = {}
            for suffix, alias in (("standard", "control"), ("ink", "ink")):
                if suffix == "ink" and form == "grid":
                    continue
                earlier = groups[
                    (arm + "/standard" if suffix == "standard" else "ink"), form
                ]
                candidate = groups[arm + "/overlap", form]
                data = {
                    k: pair(draws, earlier[k].sum(1), candidate[k].sum(1), True)
                    for k in ("core", "full")
                }
                data["both"] = pair(
                    draws, candidate["hit"].min(1), earlier["hit"].min(1), False
                )
                item[alias] = data
            out[name] = item
    return out


def gates(arms, checks, out):
    delivery = {}
    for arm in arms:
        exact = all(checks[arm + "/" + form]["changed"] == 0 for form in s.FORMS)
        better = all(
            out[arm + "/" + form]["control"]["full"]["interval"][0] > 1.0
            for form in s.FORMS
        )
        hundred = True
        for k in ("jpeg", "serif"):
            relative = out[arm + "/" + k]["ink"]
            hundred &= (
                relative["full"]["interval"][0] > 100
                and relative["both"]["interval"][0] > -0.03
            )
        delivery[arm] = dict(
            unchanged=exact,
            faster=better,
            offer=exact and better,
            hundred=exact and hundred,
        )
    return delivery


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "outcomes.py",
        s.path("seal"),
        s.cmrc.s.R / "grade.py",
        s.cmrc.s.R / "review.py",
    )
    verified = s.read("seal", pin)
    run = s.read("write", verified["write"])
    assert verified["verified"] and verified["replies"] == run["calls"]
    assert verified["files"] == run["files"]
    for k in run["files"]:
        s.asset(run, k)
    with s.cmrc.edition() as q:
        groups, summaries = collect(q, run)
    contrasts_table = contrasts(groups, run)
    status = gates(run["meta"]["weights"], verified["checks"], contrasts_table)
    metadata = [
        dict(method=k, form=f, **{name: v.tolist() for name, v in values.items()})
        for (k, f), values in groups.items()
    ]
    files = {"prices.gz": c.rows(s.W / "prices.gz", metadata)}
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        contrasts=contrasts_table,
        counts=summaries,
        decision=status,
        source=s.PRIOR,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
