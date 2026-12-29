"""Score sealed source observations, resampling pictures or whole vendor groups."""

from collections import Counter
import sys
import numpy as np
import pyarrow.parquet as pq

from research.amount_reader import amounts, grade as prior
from . import study as s, contract as l, emit, seal
from .study import c

NBOOT = 10000
MODES = emit.SYSTEMS
OTHERS = MODES[:-1]
OUTPUT = s.W / "scores.jsonl.gz"


def references():
    """Called only after both archives and the source-order seal are rechecked."""
    for group in s.cord.FOLDS:
        for info, ann in zip(
            s.cord_rows(group), s.cord.annotations(group), strict=True
        ):
            gold = amounts.label(ann)
            assert gold["size"] == info["size"]
            yield group, info["index"], info["source"], None, gold
    extra = {r["ordinal"]: r for r in s.split_rows(l.SPLIT, "report")}
    f = pq.ParquetFile(s.download.corpus("train"))
    index = 0
    for batch in f.iter_batches(
        columns=["entities.total", "words", "bboxes", "image_size"],
        batch_size=8,
        use_threads=False,
    ):
        for j in range(len(batch)):
            if index in extra:
                meta = extra.pop(index)
                m = batch.slice(j, 1).to_pylist()[0]
                w, h = meta["width"], meta["height"]
                assert [m["image_size"][k] for k in ("width", "height")] == [w, h]
                v = m["entities"]["total"] or ""
                same = [
                    b
                    for x, b in zip(m["words"], m["bboxes"], strict=True)
                    if v and x == v
                ]
                valid = [
                    b for b in same if 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h
                ]
                gold = dict(
                    value=v,
                    box=valid[0] if len(same) == len(valid) == 1 else None,
                    numeric=amounts.RUN.fullmatch(v) is not None,
                    available=valid,
                    occurrences=len(same),
                    size=[w, h],
                )
                yield "vendors", index, meta["source"], meta["vendor"], gold
            index += 1
    assert not extra


def vendor_score(f, boxes, gold):
    value = f["value"]
    ok = f["status"] == "complete"
    exact = bool(ok and gold["value"] and value == gold["value"])
    pos = gold["box"]
    hit = bool(pos and f["site"] and prior.iou(pos, boxes[f["site"] - 1]) >= 0.5)
    reachable = any(prior.iou(b, a) >= 0.5 for a in gold["available"] for b in boxes)
    return dict(
        exact=int(exact),
        selected=int(hit),
        located=int(hit and exact),
        possible=int(reachable),
        single_possible=int(pos is not None and reachable),
        single_exact=int(exact and pos is not None),
        plain_exact=int(exact and gold["numeric"]),
        complete=int(ok),
        incomplete=int(f["status"] == "incomplete"),
        empty=int(f["status"] == "absent"),
    )


def grade(lines):
    assert emit.api.m.NAMES == ("subtotal", "tax", "total", "cash", "change")
    for rec, (fold, j, sha, group, gold) in zip(lines, references(), strict=True):
        assert (rec["split"], rec["index"], rec["source"], rec["size"]) == (
            fold,
            j,
            sha,
            gold["size"],
        )
        by = {}
        for k, a in rec["arms"].items():
            if group is None:
                data = [
                    prior.role(f, v, gold["candidates"], a["boxes"])
                    for f, v in zip(a["fields"], gold["values"], strict=True)
                ]
                metrics = {m: sum(x[m] for x in data) for m in data[0]}
                metrics["all_five"] = int(metrics["exact"] == 5)
                metrics["all_placed"] = int(
                    metrics["grounded"] + metrics["absence_hit"] == 5
                )
                metrics["total"] = int(data[2]["exact"])
                metrics["fields"] = data
            else:
                metrics = vendor_score(a["fields"][2], a["boxes"], gold)
            by[k] = dict(**metrics, seconds=a["seconds"], decode=a["decode_s"])
        if group is None:
            status = [v["status"] for v in gold["values"]]
            tag = dict(present=sum(v != "absent" for v in status), status=status)
        else:
            tag = dict(
                single=int(gold["box"] is not None),
                plain=int(gold["numeric"]),
                same=gold["occurrences"],
                labelled=int(bool(gold["value"])),
            )
        yield dict(index=j, source=sha, split=fold, vendor=group, **tag, arms=by)


def designs(rows):
    identities = [x["vendor"] if x["vendor"] is not None else x["index"] for x in rows]
    u, g = np.unique(identities, return_inverse=True)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draw = rng.integers(len(u), size=(NBOOT, len(u)))
    count = np.zeros_like(draw, dtype=np.int32)
    np.add.at(count, (np.arange(NBOOT)[:, None], draw), 1)
    return g, count


def contrast(rows, key, den, arm, design, *, equal=False):
    index, mult = design
    x = np.array([r["arms"]["set"][key] - r["arms"][arm][key] for r in rows])
    n = np.asarray(den, dtype=float)
    assert x.shape == n.shape and (np.abs(x) <= n).all()
    if n.sum() == 0:
        return None
    num = np.bincount(index, x)
    bot = np.bincount(index, n)
    if equal:
        assert (bot > 0).all()
        num = num / bot
        bot = np.ones(len(num))
    pos = mult @ bot
    ok = pos > 0
    low, high = np.quantile((mult @ num)[ok] / pos[ok], [0.025, 0.975])
    return dict(
        delta=float(num.sum() / bot.sum()),
        low=float(low),
        high=float(high),
        valid=int(ok.sum()),
        plus=int(x.clip(min=0).sum()),
        minus=int((-x).clip(min=0).sum()),
        improved=int((x > 0).sum()),
        worse=int((x < 0).sum()),
    )


def timings(v):
    return dict(
        seconds=float(sum(v)),
        median=float(np.median(v)),
        p95=float(np.quantile(v, 0.95)),
    )


def report(rows):
    f = rows[0]["split"]
    assert {x["split"] for x in rows} == {f}
    vendor = f == "vendors"
    g, counts = designs(rows)
    n = len(rows)
    one = np.ones(n, dtype=int)
    if vendor:
        plain = np.array([r["plain"] for r in rows])
        single = np.array([r["single"] for r in rows])
        sample = dict(
            plain=int(plain.sum()),
            single=int(single.sum()),
            frequencies=dict(Counter(str(min(r["same"], 2)) for r in rows)),
            labelled=sum(r["labelled"] for r in rows),
        )
        sizes = {
            "exact": one,
            "plain_exact": plain,
            "single_exact": single,
            "located": single,
        }
    else:
        printed = np.array([r["present"] for r in rows])
        sample = dict(
            fields=5 * n,
            present=int(printed.sum()),
            status=dict(Counter(u for r in rows for u in r["status"])),
        )
        sizes = {
            "exact": 5 * one,
            "grounded": printed,
            "present_exact": printed,
            "absence_hit": 5 - printed,
            "all_five": one,
            "all_placed": one,
            "total": one,
        }
    by = {}
    for k in MODES:
        parts = [r["arms"][k] for r in rows]
        hits = {
            field: sum(x[field] for x in parts)
            for field in parts[0]
            if field not in ("fields", "seconds", "decode")
        }
        if vendor:
            hits["vendor_mean"] = float(
                np.mean(np.bincount(g, [x["exact"] for x in parts]) / np.bincount(g))
            )
        else:
            hits["roles"] = {
                m: [sum(r["fields"][j][m] for r in parts) for j in range(5)]
                for m in parts[0]["fields"][0]
            }
        hits.update(
            {key: timings([x[key] for x in parts]) for key in ("seconds", "decode")}
        )
        by[k] = hits
    delta = {}
    for k in OTHERS:
        delta[k] = {a: contrast(rows, a, d, k, (g, counts)) for a, d in sizes.items()}
        if vendor:
            delta[k]["vendor_mean"] = contrast(
                rows, "exact", one, k, (g, counts), equal=True
            )
    return dict(n=n, groups=counts.shape[1], **sample, methods=by, differences=delta)


def decision(p):
    v = p["vendors"]
    gain = v["differences"]["outside"]["exact"]["low"] > 0
    holds = all(
        p[k]["differences"]["outside"]["grounded"]["low"] > -0.03 for k in s.cord.FOLDS
    )
    partial = v["differences"]["first"]["exact"]["low"] > 0
    omitted = all(
        p[k]["differences"]["empty"]["grounded"]["low"] > 0 for k in s.cord.FOLDS
    )
    return dict(
        new_totals=gain,
        printed_retention=holds,
        sum_sites=partial,
        leave_unknown=omitted,
        replace=gain and holds,
        extra_total=gain and 2 * v["methods"]["set"]["exact"] > v["n"],
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.path("seal"),
        s.cord.R / "grade.py",
        *l.bindings(),
    )
    doc, lines = seal.closed(pin)
    rows = list(grade(lines))
    groups = {k: report([x for x in rows if x["split"] == k]) for k in emit.FOLDS}
    assert [(v["n"], v["groups"]) for v in groups.values()] == [
        (100, 100),
        (100, 100),
        (147, 51),
    ]
    want = decision(groups)
    print(want)
    for k, v in groups.items():
        print(k, {m: r["exact"] for m, r in v["methods"].items()})
    out = c.rows(OUTPUT, rows)
    s.finish(
        "result",
        t,
        b,
        split=l.SPLIT,
        seal=pin,
        records=doc["records"],
        scores=out,
        seed=s.SEED,
        draws=NBOOT,
        panels=groups,
        decision=want,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
