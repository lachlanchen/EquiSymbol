"""Score photographed questions only after complete four-arm replay."""

from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
from research.visual_retention import report as old
from research.print_reading.learn import assess as previous
from . import close, selection as s
from .generate import ARMS, p, c, E, C, W


OUT = E / "result.json"
LOG = W / "grades.jsonl.gz"
OLDER = "0c5ab886e64e679c7479cf83316ef087ca01a53e7b5162f9fddd94e3a5df0b46"
DRAWS = 10000
SEED = s.learn.SEED


def grade(group, r, expected):
    if group not in s.GROUPS:
        raise ValueError(group)
    kind = "science" if group in s.LABELS else "en"
    v = previous(kind, dict(record=r), expected)
    if kind == "science":
        q = re.search(r"(?<!\w)([A-Z0-9])(?!\w)", r["text"]) if v["valid"] else None
        v["loose"] = q is not None and q[1] == expected
    return v


def join(pin, earlier):
    if earlier != OLDER:
        raise ValueError("Unexpected retention comparison")
    receipt = c.read(E / "freeze.json", pin)
    answers = close.authorized(receipt["records"], pin)
    panel, _ = p.panel(receipt["inputs"])
    d = c.read(old.s.E / "result.json", earlier)
    c.verify(d["bindings"])
    assert set(v["uid"] for v in panel) == set.intersection(
        *(set(answers[a]) for a in ARMS)
    )
    tests = s.rows(receipt["selection"], "questions")
    key = s.rows(receipt["selection"], "keys")
    correct = {
        x["id"]: v["answer"]
        for x, v in zip(tests, key, strict=True)
        if x["id"] == v["id"]
    }
    assert len(correct) == len(tests)
    repeated, _ = s.earlier.prior.restore(s.old.REPEATED)
    previous_keys, evaluator, addresses = old.gold(repeated)
    assert not set(correct).intersection(previous_keys)
    output = []
    for request in panel:
        arm_scores = {}
        ident = request["id"]
        group = request["group"]
        for arm in ARMS:
            entry = answers[arm][request["uid"]]
            assert request == {k: entry[k] for k in request}
            r = entry["record"]
            if request["view"] == p.TRIAL:
                row = old.rate(group, r, previous_keys[ident], evaluator)
                obj = dict(
                    hit=bool(row["hit"]),
                    valid=row["readable"],
                    stop=row["stop"],
                    loose=bool(
                        row.get("loose", row.get("last_number_correct", row["hit"]))
                    ),
                    hash=r["visible"],
                    working=False,
                )
            else:
                obj = grade(group, r, correct[ident])
            arm_scores[arm] = obj
        output.append(
            dict(
                id=ident,
                view=request["view"],
                group=group,
                masked=request["masked"],
                scores=arm_scores,
            )
        )
    return output, receipt, addresses


def field(data, group):
    rows = [v for v in data if v["group"] == group]
    views = p.VIEWS if group in s.GROUPS else (p.TRIAL,)
    items = {}
    for row in rows:
        key = row["id"]
        entry = items.setdefault(key, {})
        if row["view"] not in views or row["view"] in entry:
            raise ValueError("Inconsistent observations")
        entry[row["view"]] = row
    if not items or any(set(v) != set(views) for v in items.values()):
        raise ValueError("Incomplete printing pair")
    return np.array(
        [
            [
                [
                    [
                        v[view]["scores"][arm][k]
                        for k in ("hit", "loose", "valid", "working")
                    ]
                    for arm in ARMS
                ]
                for view in views
            ]
            for v in items.values()
        ],
        dtype=bool,
    )


def differences(scores, boot):
    results = {}
    avg = scores.mean(0)
    for i, method in enumerate(ARMS):
        results[method] = {}
        for j, other in enumerate(ARMS):
            if i == j:
                continue
            sample = boot[:, i] - boot[:, j]
            lo, hi = np.percentile(sample, [2.5, 97.5])
            results[method][other] = dict(
                gain=int(np.sum(scores[:, i] > scores[:, j])),
                loss=int(np.sum(scores[:, i] < scores[:, j])),
                both=int(np.sum(scores[:, i] & scores[:, j])),
                neither=int(np.sum(~(scores[:, i] | scores[:, j]))),
                diff=float(avg[i] - avg[j]),
                lo=float(lo),
                hi=float(hi),
            )
    return results


def draws(x, rng, n):
    parts = []
    for j in range(0, n, 256):
        indices = rng.integers(len(x), size=(min(n - j, 256), len(x)))
        parts.append(x[indices].mean(axis=1))
    return np.concatenate(parts, axis=0)


def compare(data, count=DRAWS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    all_scores = {}
    collections = {}
    changes = []
    for key in (*s.GROUPS, *s.earlier.OLD):
        rows = field(data, key)
        n = len(rows)
        outcome = rows.all(axis=1)
        sample = draws(outcome[:, :, :2], rng, count)
        hit = outcome[:, :, 0]
        detail = {}
        for i, method in enumerate(ARMS):
            a = rows[:, :, i, :].sum(axis=0)
            detail[method] = dict(
                strict=int(hit[:, i].sum()),
                loose=int(outcome[:, i, 1].sum()),
                stopped=int(outcome[:, i, 2].sum()),
                per_view={
                    k: a[:, z].tolist()
                    for z, k in enumerate(("strict", "loose", "stopped", "working"))
                },
                stops=Counter(
                    x["scores"][method]["stop"] for x in data if x["group"] == key
                ),
            )
        collections[key] = dict(
            n=n,
            arms=detail,
            strict=differences(hit, sample[:, :, 0]),
            loose=differences(outcome[:, :, 1], sample[:, :, 1]),
        )
        if key in s.GROUPS:
            all_scores[key] = outcome[:, :, :2].mean(axis=0)
            changes.append(sample)
    overall = np.mean(list(all_scores.values()), axis=0)
    joint = np.mean(changes, axis=0)
    summary = {}
    for k, metric in enumerate(("strict", "loose")):
        summary[metric] = {}
        for i, method in enumerate(ARMS):
            differences_by_arm = {}
            for j, other in enumerate(ARMS):
                if i == j:
                    continue
                lo, hi = np.quantile(joint[:, i, k] - joint[:, j, k], [0.025, 0.975])
                differences_by_arm[other] = dict(
                    mean=float(overall[i, k] - overall[j, k]),
                    lo=float(lo),
                    hi=float(hi),
                )
            summary[metric][method] = dict(
                mean=float(overall[i, k]), vs=differences_by_arm
            )
    return dict(groups=collections, macro=summary)


def decide(primary):
    choices = {}
    for arm in s.learn.ARMS:
        gains = {
            k: v["lo"] > 0 for k, v in primary["macro"]["strict"][arm]["vs"].items()
        }
        retained = {}
        for group, z in primary["groups"].items():
            r = z["strict"][arm]["predict"]
            retained[group] = 50 * (r["gain"] - r["loss"]) >= -z["n"]
        choices[arm] = dict(
            improved=gains,
            retained=retained,
            eligible=all(gains.values()) and all(retained.values()),
        )
    win = [arm for arm, k in choices.items() if k["eligible"]]
    assert len(win) <= 1
    return dict(tests=choices, keep=win[0] if win else "predict")


def score(pin, earlier):
    t = c.start()
    if OUT.exists() or LOG.exists():
        raise FileExistsError(OUT)
    rows, meta, addresses = join(pin, earlier)
    original = compare(rows)
    remaining = [x for x in rows if not x["masked"]]
    sensitivity = compare(remaining)
    verdict = decide(original)
    ledger = c.rows(LOG, rows)
    refs = {
        **meta["bindings"],
        **addresses,
        str(E / "freeze.json"): pin,
        str(old.s.E / "result.json"): earlier,
        **c.pins(
            [
                C / "score.py",
                old.s.C / "report.py",
                s.earlier.C / "learn.py",
                Path("research/public_qa_score.py"),
            ]
        ),
    }
    c.verify(refs)
    print(
        "result",
        c.save(
            OUT,
            dict(
                bindings=refs,
                ledger=ledger,
                freeze=pin,
                seed=SEED,
                draws=DRAWS,
                primary=original,
                exclude_masked=sensitivity,
                decision=verdict,
                cost=c.cost(t),
            ),
        ),
        verdict,
    )


if __name__ == "__main__":
    score(*sys.argv[1:])
