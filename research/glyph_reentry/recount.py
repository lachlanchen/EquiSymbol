"""Recompute every original decision and interval using independent geometry and sums."""

from collections import defaultdict
import sys
import unicodedata
import math
import numpy as np
from research.printed_address import recount as before
from . import study as s, result as score, source, seal
from .study import c, prior


def compare(a, b, eps=2e-11):
    if isinstance(b, dict):
        assert set(a) == set(b)
        return max((compare(a[k], b[k], eps) for k in a), default=0.0)
    if isinstance(b, float):
        d = abs(float(a) - b)
        if not math.isfinite(d) or d > eps:
            raise ArithmeticError([a, b, d])
        return d
    if a != b:
        raise ValueError((a, b))
    return 0.0


def ratio(actual, expected):
    def diff(t):
        return t[2] - t[0], t[3] - t[1]

    u, v = diff(actual)
    p, q = diff(expected)
    overlap = math.prod(
        max(0, min(actual[e + 2], expected[e + 2]) - max(actual[e], expected[e]))
        for e in (0, 1)
    )
    return overlap / (u * v + p * q - overlap)


def verify(ref, reply, archive, find, grade, names):
    i = ref["ordinal"]
    assert (
        i
        == reply["ordinal"]
        == archive["ordinal"]
        == find["ordinal"]
        == grade["ordinal"]
    )
    assert ref["rgb"] == grade["image"] == archive["rgb"]
    high = max(ratio(rec, ref["box"]) for rec in archive["boxes"])
    short = (ref["box"][3] - ref["box"][1]) * ref["grid"][0] < ref["size"][1]
    assert grade["highest"] == high and grade["offered"] == (2 * high >= 1)
    assert (
        grade["narrow"] == ref["narrow"]
        and grade["short"] == short
        and grade["taller"] != short
    )
    assert grade["seen"] == (ref["name"] in names) and grade["seen"] != grade["new"]
    direct = ratio(find["box"], ref["box"])
    assert grade["named"] == dict(hit=direct >= 0.5, iou=direct)
    for view in s.VIEWS:
        result = grade["views"][view]
        record = reply["views"][view]
        actual = record["record"]
        predicted = " ".join(
            unicodedata.normalize("NFKC", actual["text"] or "").casefold().split()
        )
        stopped = actual["stop"] in ("close", "stop") and bool(
            (actual["text"] or "").strip()
        )
        assert result["finished"] == stopped and result["blank"] == (
            archive["queries"][view]["pixels"] is None
        )
        exact = predicted == ref["name"] and stopped
        assert result["exact"] == exact
        for k in score.ALL:
            if k in s.ARMS:
                cut = archive["views"][view]["arms"][k]
                assert cut["box"] == archive["boxes"][cut["choice"]]
            else:
                cut = record["maps"][k]
            if k == "patch":
                value = before.score(before.raw(cut, ref), ref, exact)["iou"]
            else:
                value = ratio(cut["box"], ref["box"])
            assert result["arms"][k] == dict(
                hit=value >= 0.5, joint=value >= 0.5 and exact, iou=value
            )
    ns = dict(index=archive["index_ns"], named=find["ns"])
    for v in s.VIEWS:
        ns[v + "_query"] = archive["queries"][v]["query_ns"]
        ns[v + "_rank"] = archive["views"][v]["rank_ns"]
    assert grade["ns"] == ns and grade["proposals"] == len(archive["boxes"])


def differences(grades):
    def one(key, view="intact", f="hit"):
        return np.asarray([r["views"][view]["arms"][key][f] for r in grades], float)

    values = {
        "named_vs_image": np.array([r["named"]["hit"] for r in grades]) - one("image")
    }
    for key in score.ALL:
        for field in ("hit", "joint", "iou"):
            a = one(key, f=field)
            if key != "combined":
                values["vs_" + key + "_" + field] = one("combined", f=field) - a
            if field != "iou":
                values[key + "_vs_exchange_" + field] = a - one(key, "exchanged", field)
    return values


def recalculate(ids, values, repeats):
    keys = list(values)
    ordered = {}
    order = [ordered.setdefault(k, len(ordered)) for k in ids]
    matrix = np.stack([values[k] for k in keys], 1)
    n = len(ordered)
    sums = np.zeros((n, len(keys) + 1))
    np.add.at(sums, order, np.column_stack((np.ones(len(ids)), matrix)))
    rng = np.random.Generator(np.random.PCG64(1200439))
    stats = np.empty((repeats, len(keys)))
    for i in range(0, repeats, 128):
        draw = rng.choice(n, (min(repeats - i, 128), n))
        weights = np.stack([np.bincount(z, minlength=n) for z in draw])
        block = weights @ sums
        stats[i : i + len(block)] = block[:, 1:] / block[:, :1]
    lo, hi = np.percentile(stats, (2.5, 97.5), axis=0)
    return {
        k: dict(
            low=float(lo[j]),
            high=float(hi[j]),
            mean=float(values[k].mean()),
            wins=int(np.count_nonzero(values[k] > 0)),
            losses=int(np.count_nonzero(values[k] < 0)),
        )
        for j, k in enumerate(keys)
    }


def pairs(rows, old, reply, direct):
    photos = defaultdict(list)
    for i, row in enumerate(rows):
        photos[row["rgb"]].append(i)
    eligible = []
    for group in photos.values():
        for j in group:
            second = rows[j]
            options = [
                i
                for i in group
                if i < j
                and rows[i]["name"] != second["name"]
                and ratio(rows[i]["box"], second["box"]) == 0
            ]
            if options:
                eligible.append((min(options), j))
                break
    output = {}
    for k in (*score.ALL, "named"):

        def match(i, j):
            if k == "named":
                entry = direct[i]
            elif k in score.COMPARE:
                entry = old[i]["views"]["intact"]["maps"][k]
            else:
                entry = reply[i]["views"]["intact"]["arms"][k]
            if k == "patch":
                return before.score(before.raw(entry, rows[i]), rows[j], False)["hit"]
            return ratio(entry["box"], rows[j]["box"]) >= 0.5

        output[k] = dict(
            own=sum(match(i, i) and match(j, j) for i, j in eligible),
            reversed=sum(match(i, j) and match(j, i) for i, j in eligible),
        )
    return dict(n=len(eligible), choices=output)


def totals(rows):
    def avg(vals):
        return float(np.mean(list(vals)))

    views = {}
    for v in s.VIEWS:
        obs = [r["views"][v] for r in rows]
        correct = np.array([g["exact"] for g in obs])
        stats = {
            name: sum(d[name] for d in obs) for name in ("finished", "blank", "exact")
        }
        stats["eligible_joint"] = int(
            (correct & np.array([a["offered"] for a in rows])).sum()
        )
        results = {}
        for k in score.ALL:
            iou = np.array([g["arms"][k]["iou"] for g in obs])
            hit = iou >= 0.5
            results[k] = dict(
                iou=avg(iou),
                found=int(hit.sum()),
                joint=int((hit & correct).sum()),
                wrong_spelling=int((hit & ~correct).sum()),
                correct_spelling_miss=int((~hit & correct).sum()),
            )
        views[v] = dict(**stats, arms=results)
    return dict(
        views=views,
        photos=len({x["image"] for x in rows}),
        rows=len(rows),
        max_iou=avg(x["highest"] for x in rows),
        offered=sum(x["highest"] >= 0.5 for x in rows),
        named_iou=avg(x["named"]["iou"] for x in rows),
        named_hit=sum(x["named"]["hit"] for x in rows),
        proposals=sum(x["proposals"] for x in rows),
    )


def main(pin):
    t = s.begin("recount")
    original, b = s.read("result", pin)
    _, _, entry, refs, answers, _, direct = score.access(
        original["seal"], original["named"]
    )
    assert original["seed"] == 1200439 and original["draws"] == 10000
    b.update(s.bind(s.R / "recount.py", prior.R / "recount.py"))
    fit, _ = s.read("matcher", entry["matcher"])
    inputs, _ = source.read(fit["source"], [source.KEYS])
    names = {
        r["text"] for r in c.consume(source.KEYS, inputs["files"][source.KEYS.name])
    }
    records = list(seal.records(entry))
    grades = list(c.consume(s.W / score.LEDGER, original["ledger"]))
    for i, part in enumerate(zip(refs, answers, records, direct, grades, strict=True)):
        verify(*part, names)
        if (i + 1) % 256 == 0:
            print("checked", i + 1, flush=True)
    comp = recalculate([r["rgb"] for r in refs], differences(grades), 10000)
    paired = pairs(refs, answers, records, direct)
    assert paired["n"] == 159
    groups = {}
    for k in score.SET:
        subset = grades if k == "all" else [g for g in grades if g[k]]
        groups[k] = totals(subset) if subset else dict(rows=0)
    at = {k: d["low"] for k, d in comp.items()}
    show = paired["choices"]["named"]
    language = (
        min(
            at["vs_" + k + "_" + f]
            for k in ("map", "transferred")
            for f in ("hit", "joint")
        )
        > 0
    )
    service = (
        min(at["vs_distribution_hit"], at["vs_distribution_joint"], at["vs_image_hit"])
        > 0
    )
    tests = dict(
        mechanism=language,
        application=service,
        both=language and service,
        uses_map=at["vs_reply_hit"] > 0,
        named=at["named_vs_image"] > 0 and show["own"] > show["reversed"],
        above_absolute=min(at["vs_absolute_hit"], at["vs_absolute_joint"]) > 0,
    )
    clocks = {
        k: dict(
            total_ns=sum(t["ns"][k] for t in grades),
            median_ns=float(np.quantile([t["ns"][k] for t in grades], 0.5)),
        )
        for k in grades[0]["ns"]
    }
    check = dict(
        comparisons=comp, decision=tests, groups=groups, pairs=paired, elapsed=clocks
    )
    diff = compare(check, {k: original[k] for k in check})
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        verified=True,
        max_difference=diff,
        decision=tests,
        cases=len(grades),
        checks=len(grades) * (2 * len(score.ALL) + 1),
        intervals=len(comp),
        pairs=paired["n"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
