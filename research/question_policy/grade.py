"""Path evaluation on previous observations. No candidate text reaches the selector."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.conditional_reading import grade as previous, switches
from . import routes, study as s
from .study import c

SWITCH = "6b9b6bcbd4df844b727c3208c5b2df04f51885cf5d9a9d18d34638e44d8face0"
OUTPUT = "outcomes.gz"
MODES = ("own", "displaced")
CONTROLS = ("full", "displaced", "reference", "joint", "motion", "shared", "tagged")


def path(key, r, sample):
    state = r[key]
    if state is None:
        assert sample["failure"]
        return 0.0
    if not state["motion"]:
        return sample["joint"]
    return sample["neutral"] if state["entered"] else sample["motion"]


def records(fp):
    model = s.read("routes", fp)
    old = s.old.read("switch", SWITCH)
    a = s.old.read("check", s.CHECK)
    assert old["check"] == s.CHECK and a["verified"] and old["verified"]
    reference = s.old.read("result", a["result"])
    groups = defaultdict(dict)
    for row in s.old.rows(reference, previous.TABLE):
        if row["panel"] not in previous.FIRST or row["label"] not in (
            "full",
            "shared",
            "tagged",
        ):
            continue
        key = (row["panel"], row["i"], row["turn"])
        groups[key][row["label"]] = row
    for row, stamp in zip(
        s.rows(model, routes.OUTPUT), s.old.rows(old, switches.FILE), strict=True
    ):
        panel = row["panel"]
        key = (panel, row["i"], row["turn"])
        assert key == (stamp["panel"], stamp["i"], stamp["turn"])
        assert stamp["failure"] == row["missing"]
        if not stamp["failure"]:
            assert stamp["break_at"] == (row["index"] == 1)
        prior = groups.pop(key)
        original = prior["full"]
        assert original["f1"] == stamp["input"]["value"]
        ref = panel == "coqa"
        scores = {k: v["f1"] for k, v in prior.items()}
        for name in ("motion", "joint", "neutral"):
            scores[name] = stamp[name]
        scores["reference"] = stamp["motion" if ref else "joint"]
        for k in MODES:
            scores[k] = path(k, row, stamp)
        chosen = row["own"]
        info = dict(
            active=chosen is not None,
            required=ref,
            previous=None
            if original["route"] is None
            else original["route"] == "motion",
            chosen=chosen["motion"] if chosen else None,
            entering=chosen["entered"] if chosen else None,
        )
        assert info["active"] == (original["route"] is not None)
        yield dict(
            panel=panel,
            group=original["group"],
            i=row["i"],
            turn=row["turn"],
            **({"domain": original["domain"]} if ref else {}),
            register=row.get("register"),
            scores=scores,
            **info,
        )
    assert not groups


def average(rows, key):
    return float(np.mean([r["scores"][key] for r in rows])) if rows else None


def stats(rows):
    active = [r for r in rows if r["active"]]
    both = Counter()
    for r in active:
        before = r["previous"] == r["required"]
        now = r["chosen"] == r["required"]
        both[
            ("kept" if now else "lost") if before else ("gained" if now else "neither")
        ] += 1
    return dict(
        n=len(rows),
        read=len(active),
        entered=sum(r["entering"] for r in active),
        choices={k: both[k] for k in ("kept", "lost", "gained", "neither")},
        f1={k: average(rows, k) for k in ("own", *CONTROLS)},
    )


def ceiling(rows):
    table = defaultdict(Counter)
    for r in rows:
        if r["active"]:
            table[r["register"]][r["required"]] += 1
    return dict(
        questions=len(table),
        ambiguous=sum(len(c) > 1 for c in table.values()),
        n=sum(sum(c.values()) for c in table.values()),
        attainable=sum(max(c.values()) for c in table.values()),
    )


def decide(metrics, paired, pool):
    check = {k: pool[k]["interval"][0] > 0 for k in ("full", "displaced")}
    for lang in previous.FIRST:
        check[lang + "_retain"] = paired[lang]["reference"]["interval"][0] > -0.03
        check[lang + "_f1"] = metrics[lang]["all"]["f1"]["own"] > (
            0.55 if lang == "zh" else 0.4
        )
    return dict(support=check, advance=all(check.values()))


def compare(rows):
    metrics = {}
    paired = {}
    distribution = defaultdict(list)
    for p in previous.FIRST:
        subset = sorted([r for r in rows if r["panel"] == p], key=previous.address)
        stat = metrics[p] = dict(
            all=stats(subset),
            first=stats([r for r in subset if r["turn"] == 0]),
            later=stats([r for r in subset if r["turn"] != 0]),
            domains={},
        )
        for g in sorted(set(r.get("domain", p) for r in subset)):
            stat["domains"][g] = stats([r for r in subset if r.get("domain", p) == g])
        ids, times, n = previous.replicate(subset)
        paired[p] = {}
        for k in CONTROLS:
            changes = np.array([r["scores"]["own"] - r["scores"][k] for r in subset])
            sample = (
                times @ np.bincount(ids, weights=changes, minlength=times.shape[1])
            ) / n
            paired[p][k] = dict(
                delta=float(changes.mean()), interval=previous.interval(sample)
            )
            distribution[k].append(sample)
    pooled = {
        k: dict(
            delta=float(np.mean([b[k]["delta"] for b in paired.values()])),
            interval=previous.interval(np.mean(distribution[k], axis=0)),
        )
        for k in CONTROLS
    }
    return dict(
        metrics=metrics,
        paired=paired,
        pooled=pooled,
        decision=decide(metrics, paired, pooled),
        ceiling=ceiling(rows),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "routes.py",
        s.R / "verify.py",
        c.check(s.path("verify"), pin),
        s.old.R / "grade.py",
        s.old.R / "switches.py",
        s.old.path("result"),
        s.old.path("switch"),
    )
    guard = s.read("verify", pin)
    assert guard["verified"]
    rows = list(records(guard["routes"]))
    report = compare(rows)
    assert len(rows) == 10379
    print(report["decision"], flush=True)
    files = {OUTPUT: c.rows(s.W / OUTPUT, rows)}
    s.finish("result", t, b, verify=pin, files=files, paths=SWITCH, **report)


if __name__ == "__main__":
    main(sys.argv[1])
