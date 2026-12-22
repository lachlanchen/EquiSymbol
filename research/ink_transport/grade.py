"""The original scorer has four fixed slots. Use two overlapping arrangements.

The first table includes Original, Ink and both transport fits. The second
includes Answer, Shuffle and the same two fits. Restore actual model names
before any contrast is reported. Recheck every control against the original
results and both new methods across arrangements.
"""

import sys
from research.ink_prediction import (
    assess as oldscore,
    study as old,
    sources,
    emit,
    tenths,
)
from research.visual_dialogue import common as c, grade
from . import study as s, seal

ORDERS = (("original", "ink", "state", "odds"), ("answer", "shuffle", "state", "odds"))
MODES = ("photograph", "typed")
REQUESTS = old.PREVIOUS + old.N * 2


def remap(features, forward):
    out = {}
    for name, stat in features.items():
        if name == "metrics":
            out[name] = {forward[k]: v for k, v in stat.items()}
        elif name == "paired":
            new = {}
            for pair, val in stat.items():
                keys, view = pair.split("/")
                dest = "-".join(forward[k] for k in keys.split("-")) + "/" + view
                if dest in new:
                    raise ValueError("Collapsed comparison")
                new[dest] = val
            out[name] = new
        else:
            out[name] = stat
    return out


def scored(raw, order, invert=False):
    mapping = dict(zip(old.ARMS, order, strict=True))
    if invert:
        mapping = {v: k for k, v in mapping.items()}
    a = remap(raw["transfer"], mapping)
    b = {k: remap(v, mapping) for k, v in raw["retention"].items()}
    return dict(transfer=a, retention=b)


def join(tables, initial):
    """Merge exactly equal overlaps. All control scores are fixed."""
    transfer = initial["transfer"]
    retained = initial["retention"]
    if (transfer["questions"], transfer["photos"]) != (5000, 3166):
        raise ValueError("Size change")

    def grow(seq):
        out = {"metrics": {}, "paired": {}}
        for part in seq:
            for k, v in part.items():
                if k not in ("metrics", "paired"):
                    assert out.setdefault(k, v) == v
                else:
                    for name, stat in v.items():
                        if out[k].setdefault(name, stat) != stat:
                            raise ValueError(f"Non-identical overlap: {k} {name}")
        if set(out["metrics"]) != set(old.ARMS + s.FITS):
            raise ValueError("Incomplete comparison")
        return out

    a = grow([transfer] + [g["transfer"] for g in tables])
    b = {k: grow([retained[k]] + [g["retention"][k] for g in tables]) for k in retained}
    if len(a["paired"]) != 36 or any(set(g["retention"]) != set(b) for g in tables):
        raise ValueError("Incomplete pairing")
    return dict(transfer=a, retention=b)


def decisions(compare, compression):
    out = {}
    table = compare["transfer"]["paired"]
    for name in s.FITS:
        limits = {
            "above_original": table[name + "-original/photograph"]["lower"] > 0,
            "maintains_ink": table[name + "-ink/photograph"]["lower"] > -0.01,
            "maintains_type": table[name + "-original/typed"]["lower"] > -0.01,
            "update_size": compression >= 100,
        }
        for k in grade.MAIN[:4]:
            bound = -0.03 if k in grade.PAIRED else -0.02
            limits[k] = (
                compare["retention"][k]["paired"][name + "-original/photograph"][
                    "lower"
                ]
                > bound
            )
        out[name] = dict(checks=limits, substitute=all(limits.values()))
    out["metric"] = table["odds-state/photograph"]["lower"] > 0
    return out


def authenticate(pin):
    report = s.read("sealed", pin)
    if report["cases"] != 26542:
        raise ValueError("Missing a new arm or question")
    manifest = seal.closures(report["emissions"])
    previous, db = oldscore.authenticate(report["prior"])
    if previous["inputs"] != report["sources"]:
        raise ValueError("Changed panels")
    for task, arm, rows in seal.records(manifest, False):
        cases = {(r["row"], r["view"]): r for r in rows}
        if cases.keys() != db[task]["original"].keys():
            raise ValueError("Missing case or view")
        for k, item in cases.items():
            earlier = db[task]["original"][k]
            if any(
                item[f] != earlier[f]
                for f in ("id", "images", "input", "group", "limit", "n")
            ):
                raise ValueError("Inconsistent input")
        db[task][arm] = cases
    return report, db


def assign(db, order):
    # Map roles by dictionary key, never JSON dictionary order or answer.
    return {
        task: {slot: values[arm] for slot, arm in zip(old.ARMS, order, strict=True)}
        for task, values in db.items()
    }


def ledger(tag, key):
    return s.W / (tag + "-" + key + ".jsonl.gz")


def table(data, db, tag):
    refs = list(oldscore.photos(data.turns, db[emit.SCENES]))
    for row in refs:
        for arm, view in oldscore.KEYS:
            q = row["scores"][arm][view]
            q["primary"] = tenths.consensus(q) / 10
    if len(refs) != 5000 or not all(r["clean"] for r in refs):
        raise ValueError("Source stratum changed")
    tasks = list(oldscore.retained(db[emit.RETENTION]))
    if len(tasks) != 1165:
        raise ValueError("Missing retention questions")
    files = {
        k: c.rows(ledger(tag, k), v) for k, v in (("photo", refs), ("panel", tasks))
    }
    ret = oldscore.breadth(tasks)
    return dict(transfer=oldscore.summary(refs), retention=ret), files


def main(pin, result, recount):
    start = s.begin("result")
    report, db = authenticate(pin)
    initial = old.read("result", result)
    prior = old.read("recount", recount)
    if (
        initial["sealed"] != report["prior"]
        or prior["bindings"][str(old.path("result"))] != result
    ):
        raise ValueError("Earlier controls changed")
    bindings = report["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        old.path("result"),
        old.path("recount"),
        grade.CODE,
        old.R / "assess.py",
        old.R / "tenths.py",
    )
    fitted = s.read("fit", report["fit"])
    records = []
    files = {}
    with sources.Transfer(report["sources"]) as data:
        for order in ORDERS:
            tag = order[0]
            raw, files[tag] = table(data, assign(db, order), tag)
            records.append(scored(raw, order))
            print("checked", order, flush=True)
    merged = join(records, initial)
    verdict = decisions(merged, fitted["compression"])
    s.publish(
        "result",
        start,
        bindings,
        **merged,
        prior_result=result,
        prior_recount=recount,
        orders=ORDERS,
        sealed=pin,
        fit=report["fit"],
        files=files,
        decision=verdict,
        photo_seed=old.SEED,
        retention_seed=grade.SEED,
        draws=oldscore.DRAWS,
    )
    print(verdict, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
