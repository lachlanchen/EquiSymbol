"""Recompute the score and the paired draws from raw labels and issued packets."""

from collections import Counter
import re
import sys

import numpy as np

from . import study as s, seal
from .study import c


def money(label):
    return re.findall(r"[-+]?[0-9]+(?:[.,][0-9]+)*", label)


def truth(ann):
    made = {}
    for line in ann["valid_line"]:
        key = line["category"]
        if key not in s.ROLES:
            continue
        data = made.setdefault(key, [])
        matches = [
            (v, w["quad"])
            for w in line["words"]
            if not w["is_key"]
            for v in money(w["text"])
        ]
        if matches:
            data.append(matches[-1])
    size = ann["meta"]["image_size"]
    fields = []
    for role in s.ROLES:
        if role not in made:
            fields.append(("absent", "?", []))
            continue
        values = made[role]
        if len({x[0] for x in values}) != 1:
            fields.append(("conflict" if values else "unreadable", None, []))
            continue
        targets = []
        for _, quad in values:
            X = [int(quad["x" + str(i)]) for i in range(1, 5)]
            Y = [int(quad["y" + str(i)]) for i in range(1, 5)]
            b = [
                max(0, min(X)),
                max(0, min(Y)),
                min(size["width"], max(X)),
                min(size["height"], max(Y)),
            ]
            if b[0] < b[2] and b[1] < b[3]:
                targets.append(b)
        fields.append(("present", values[0][0], targets))
    return fields


def compact(x):
    for v in x["fields"]:
        if v["status"] == "incomplete":
            yield None, (x["boxes"][v["site"] - 1] if v["witness"] else None)
        elif not v["site"]:
            yield "?", None
        else:
            yield v["value"], x["boxes"][v["site"] - 1]


def text(y):
    x = y["record"]
    a = x["text"]
    if x["stop"] in ("stop", "close") and isinstance(a, str):
        return a.strip()
    return None


def issue(name, r):
    if "fields" in r:
        return list(compact(r))
    if name == "form":
        a = text(r["passages"][0])
        b = [s.strip() for s in (a or "").splitlines()]
        if len(b) != 5 or "" in b:
            b = [None] * 5
    else:
        b = [text(z) for z in r["passages"]]
    return [(v, None) for v in b]


def visible(x):
    return x == "?" or bool(x and money(x) == [x])


def covers(a, b):
    if a is None:
        return False
    pair = [a, b]
    intersection = 1
    for j in range(2):
        intersection *= max(0, min(p[j + 2] for p in pair) - max(p[j] for p in pair))
    return 3 * intersection >= sum((x2 - x) * (y2 - y) for x, y, x2, y2 in pair)


def verify(gold, proposed, sites, expected):
    for (status, g, allowed), (value, where), prior in zip(
        gold, proposed, expected, strict=True
    ):
        hit = visible(value) and g == value
        keep = (
            visible(value)
            and g is not None
            and re.sub("[.,]", "", value) == re.sub("[.,]", "", g)
        )
        located = any(covers(where, box) for box in allowed)
        is_present = status != "absent"
        assert prior == dict(
            exact=hit,
            present_exact=hit and is_present,
            digits=keep,
            present_digits=keep and is_present,
            absence_hit=hit and not is_present,
            absence_output=value == "?",
            format_error=not visible(value),
            incomplete=value is None,
            location=located,
            grounded=located and hit,
            available=any(covers(a, b) for a in sites for b in allowed),
        )


def intervals(ledger, summary):
    rgb = [x["rgb"] for x in ledger]
    groups = sorted(set(rgb), key=rgb.index)
    n = len(groups)
    fields = np.asarray([sum(t != "absent" for t in z["statuses"]) for z in ledger])
    assert int(fields.sum()) == summary["present"] and n == summary["distinct"]
    assert Counter(t for z in ledger for t in z["statuses"]) == summary["status"]
    indices = np.random.default_rng(1200429).integers(n, size=(10000, n))

    def check(u, v, z):
        def group(series):
            return np.bincount([groups.index(x) for x in rgb], weights=series)[
                indices
            ].sum(1)

        top, bottom = group(u), group(v)
        clean = bottom != 0
        assert z["samples"] == int(clean.sum())
        a = [sum(u) / sum(v), *np.percentile(top[clean] / bottom[clean], [2.5, 97.5])]
        assert np.allclose(a, [z["value"], z["lo"], z["hi"]], rtol=1e-12, atol=1e-12)

    def vector(k, t):
        def item(row):
            data = row["arms"][k]
            if t in ("seconds", "all_five"):
                return data[t]
            return sum(x[t] for x in data["fields"])

        return np.array([item(row) for row in ledger], dtype=np.float64)

    count = 0
    for name, r in summary["methods"].items():
        for f, z in r["per_role"].items():
            table = [
                sum(t["arms"][name]["fields"][i][f] for t in ledger) for i in range(5)
            ]
            assert table == z and sum(table) == r[f]
        assert r["all_five"] == vector(name, "all_five").sum()
        if name == "joint":
            continue
        for metric, entry in summary["joint_minus"][name].items():
            if metric == "time_ratio":
                check(vector(name, "seconds"), vector("joint", "seconds"), entry)
            else:
                den = (
                    np.ones(len(ledger))
                    if metric == "all_five"
                    else np.full(len(ledger), 5)
                    if metric in ("exact", "digits")
                    else fields
                )
                check(vector("joint", metric) - vector(name, metric), den, entry)
            count += 1
    return count


def main(pin):
    start, b = s.begin("recount")
    record, links = s.linked("grade", pin)
    _, records, _ = seal.closed(record["closure"])
    a = iter(records["small"])
    u = iter(records["general"])
    ledger = c.consume(s.W / "grades.jsonl.gz", record["ledger"])
    checks = {}
    for fold in s.FOLDS:
        seen = []
        for meta in s.annotations(fold):
            small, general, target = next(a), next(u), next(ledger)
            assert small["rgb"] == general["rgb"] == target["rgb"]
            assert small["split"] == general["split"] == target["split"] == fold
            ref = truth(meta)
            assert [i[0] for i in ref] == target["statuses"]
            literal = [v for status, v, _ in ref if status == "present"]
            assert (len(set(literal)) != len(literal)) == target["duplicate"]
            for name, doc in (small["arms"] | general["arms"]).items():
                row = target["arms"][name]
                assert (
                    doc["seconds"] == row["seconds"]
                    and doc["decode_s"] == row["decode_s"]
                )
                verify(ref, issue(name, doc), doc.get("boxes", []), row["fields"])
                assert row["all_five"] == all(i["exact"] for i in row["fields"])
            seen.append(target)
        assert len(seen) == 100
        checks[fold] = dict(
            sources=len(seen),
            field_assessments=25 * len(seen),
            intervals=intervals(seen, record["splits"][fold]),
        )
    assert all(next(x, None) is None for x in (a, u, ledger))
    improvements = {
        k: all(
            r["joint_minus"][k]["exact"]["lo"] > 0 for r in record["splits"].values()
        )
        for k in ("independent", "constrained")
    }
    times = []
    accuracy = []
    for reading in record["splits"].values():
        for key in ("form", "questions"):
            q = reading["joint_minus"][key]
            times.append(q["time_ratio"]["lo"])
            accuracy.extend([q["exact"]["lo"], q["present_exact"]["lo"]])
    exact = min(accuracy) > -0.02
    fast = min(times) > 100
    decision = dict(
        joint_improvement=improvements["independent"],
        attributed_to_training=all(improvements.values()),
        parity=exact,
        timing_above_100=fast,
        matched_hundredfold=fast and exact,
    )
    assert decision == record["decision"]
    s.finish(
        "recount",
        start,
        b | links,
        grade=pin,
        checks=checks,
        decision=decision,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
