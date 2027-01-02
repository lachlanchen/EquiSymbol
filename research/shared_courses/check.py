"""Recount changes with cluster multiplicities and cross-check original task totals."""

from collections import Counter, defaultdict
from math import isclose, fsum
import sys
import numpy as np
from . import study as s, ledger, training
from .study import c


def reconstruct(fit):
    sizes = {k: v["batches"] for k, v in fit["exposure"]["course"].items()}
    order = fit["exposure"]["schedule"]["tasks"]
    assert order == ["read", "translate", "number", "work"]
    counts = Counter()
    targets = Counter()
    correct = Counter()
    examples = Counter()
    losses = Counter()
    total = sum(sizes.values())
    errors = Counter()
    last = (-1, 1, -1)
    for j, entry in enumerate(s.rows(fit, training.LOG), 1):
        task = entry["task"]
        place = order.index(task)
        a = counts[task] * 2 + 1
        b = sizes[task] * 2
        x, y, v = last
        assert x * b < a * y or (x * b == a * y and v < place)
        last = (a, b, place)
        counts[task] += 1
        assert entry["index"] == j and entry["local_index"] == counts[task]
        for k in order:
            errors[k] = max(errors[k], abs(total * counts[k] - j * sizes[k]))
        assert entry["rate"] > 0 and entry["norm"] >= 0 and entry["mean_nats"] >= 0
        assert 0 <= entry["correct"] <= entry["targets"]
        targets[task] += entry["targets"]
        correct[task] += entry["correct"]
        examples[task] += entry["batch"][0]
        losses[task] += entry["mean_nats"] * entry["targets"]
    assert counts == sizes and sum(counts.values()) == 11559
    assert [errors[k] for k in order] == fit["exposure"]["schedule"]["peak_numerators"]
    for k in order:
        task = fit["by_task"][k]
        assert targets[k] == task["targets"] and correct[k] == task["top"]
        assert isclose(losses[k] / targets[k], task["mean_nats"], abs_tol=1.0e-12)
        assert examples[k] == fit["exposure"]["course"][k]["examples"]
    assert sum(targets.values()) == fit["train"]["targets"]
    assert sum(correct.values()) == fit["train"]["top"]
    return dict(
        batches=counts,
        exposures=examples,
        decisions=targets,
        correct=correct,
        peak_numerators=errors,
    )


def independent(rows):
    # Use integer group multiplicities on both columns instead of sampled differences.
    groups = {}
    raw = []
    tally = Counter()
    for obj in rows:
        group = groups.setdefault(obj["group"], len(groups))
        a, b = (obj[k][obj["metric"]] for k in ("independent", "shared"))
        tally["better"] += b > a
        tally["worse"] += b < a
        raw.append((group, a, b))
    n = len(groups)
    bank = np.zeros((n, 3))
    for i, a, b in raw:
        bank[i] += [a, b, 1]
    rng = np.random.default_rng(30270514)
    draws = []
    for _ in range(20):
        picked = rng.integers(0, n, (500, n))
        ids = picked + n * np.arange(500)[:, None]
        weights = np.bincount(ids.flatten(), minlength=500 * n).reshape(500, n)
        total = weights @ bank
        draws.extend((total[:, 1] - total[:, 0]) / total[:, 2])
    draws.sort()

    def bound(p):
        u = (len(draws) - 1) * p
        i = int(u)
        return draws[i] + (u - i) * (draws[i + 1] - draws[i])

    assert len(draws) == 10000
    a = fsum(r[1] for r in raw)
    b = fsum(r[2] for r in raw)
    return dict(
        n=len(rows),
        groups=n,
        independent=a,
        shared=b,
        difference=(b - a) / len(rows),
        low=bound(0.025),
        high=bound(0.975),
        **tally,
    )


def reference(doc):
    old = ledger.a.s.read("score", doc["reading"])
    trans = ledger.t.s.read("score", doc["translation"])
    calc = ledger.d.s.read("result", doc["arithmetic"])
    paired = doc["paired"]
    for k, panel in old["panels"].items():
        results = panel["outcomes"]["trained_page"]
        if k.startswith("support_"):
            assert paired[k + "/positive"]["independent"] == results["exact"]
            assert paired[k + "/negative"]["independent"] == results["refused"]
            assert paired[k + "/positive"]["n"] == paired[k + "/negative"]["n"] == 128
        else:
            assert paired[k]["independent"] == results["exact"]
            assert paired[k]["n"] == panel["n"]
    for k, panel in trans["panels"].items():
        for label in ("picture", "typed"):
            info = panel["score"][label]["adapted_run"]
            pair = paired[k + "/" + label]
            assert (pair["n"], pair["groups"]) == (panel["units"], panel["documents"])
            assert isclose(
                pair["independent"] / pair["n"], info["order"], abs_tol=1.0e-12
            )
            assert (
                doc["outcomes"][k + "/" + label]["independent"]["complete"]
                == info["complete"]
            )
    for k, panel in calc["report"].items():
        for label in ("picture", "typed"):
            for method in ("work", "number"):
                pre = panel["arms"]["trained_" + method]["families"][label]
                key = f"{k}/{label}/{method}"
                assert paired[key]["independent"] == pre["count"]
                assert (
                    doc["outcomes"][key]["independent"]["complete_families"]
                    == pre["complete"]
                )


def main(pin):
    now, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "ledger.py",
        s.R / "training.py",
        c.check(s.path("score"), pin),
    )
    doc = s.read("score", pin)
    training_check = reconstruct(s.read("fit", doc["fit"]))
    reference(doc)
    groups = defaultdict(list)
    for row in s.rows(doc, ledger.LEDGER):
        groups[row["key"]].append(row)
    assert (
        len(groups) == len(doc["paired"]) == 32
        and sum(map(len, groups.values())) == doc["records"] == 6428
    )
    drift = 0.0
    for key, rows in groups.items():
        check = independent(rows)
        old = doc["paired"][key]
        assert old.keys() == check.keys()
        drift = max(drift, max(abs(check[name] - old[name]) for name in check))
    assert drift < 1.0e-10
    verdict = doc["decision"]
    flags = {}
    for key, comp in doc["paired"].items():
        if key in verdict["primary"]:
            allowed = 0.02 if key == "typeset/picture" else 0.03
            flags[key] = comp["difference"] >= -allowed and comp["low"] >= -allowed
        elif key.endswith("/positive") or key.startswith(("en/", "zh/")):
            flags[key] = comp["difference"] >= -0.05
    assert len(flags) == 19
    enough = doc["outcomes"]["typeset/picture"]["shared"]["complete"] >= 313
    assert verdict["recommend"] == (all(flags.values()) and enough)
    s.finish(
        "check",
        now,
        b,
        score=pin,
        training=training_check,
        rows=6428,
        intervals=len(groups),
        max_drift=float(drift),
        conditions=flags,
        completion=enough,
        recommend=verdict["recommend"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
