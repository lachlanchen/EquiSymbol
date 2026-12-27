"""Exact stopped images and ordered similarity, without a transcription grader."""

from collections import Counter
from base64 import b64decode
from zipfile import ZipFile
import sys
import numpy as np
from rapidfuzz.distance import Levenshtein

from . import study as o, release as r
from .study import c


PAIRS = [
    (x, y)
    for x in o.FITS
    for y in ("lead", "quotation", x + "/other_q", x + "/other_p")
] + [("follow", "jump"), ("fold", "jump"), ("fold", "follow")]
METRICS = ("exact", "any", "edit", "best_edit")
RESAMPLES = 10000


def distance(a, b):
    # Use a lossless local renumbering even for bitmap words containing zeros.
    ids = {x: i for i, x in enumerate(dict.fromkeys(a + b))}
    return Levenshtein.distance([ids[x] for x in a], [ids[x] for x in b])


def part(text, source):
    return bool(text) and any(
        text == source[j : j + len(text)] for j in range(len(source) - len(text) + 1)
    )


def category(answer, p, q):
    if part(answer, p) or part(answer, q):
        return "span"
    return "new" if set(answer) - set(p + q) else "dispersed"


def name(arm, mode):
    return arm if mode == "normal" else arm + "/" + mode


def matches(out, rec, p, q, bank, answer, alts):
    done = rec["stop"] != "cap"
    seen = set(p + q)
    written = Counter(t for t in out if t not in seen)
    want = Counter(t for t in answer if t not in seen)
    scores = {v: 1 - distance(out, v) / max(len(v), len(out)) for v in alts}
    assert len(scores) > 0 and answer in scores
    worst = min(scores.values())
    assert worst >= 0
    path = Counter(t[1] for t in rec.get("trace", [])[: len(out)])
    return dict(
        exact=int(done and out == answer),
        any=int(done and out in scores),
        edit=scores[answer],
        best_edit=max(scores.values()),
        stop=int(done),
        first=int(out[:1] == answer[:1]),
        first4=int(out[:4] == answer[:4]),
        length=len(out),
        input_cells=sum(t in seen for t in out),
        outside_bank=sum(t not in bank for t in out),
        from_p=int(part(out, p)),
        from_q=int(part(out, q)),
        from_either=int(part(out, p) or part(out, q)),
        new_cells=sum(written.values()),
        new_hit=sum((written & want).values()),
        new_needed=sum(want.values()),
        missing_bank=sum(t not in bank for t in answer),
        unreachable=int(bool(set(answer) - bank - seen)),
        draw=path[0],
        jump=path[1],
        follow=path[2],
        ink=rec["display"],
        cells=len(answer),
    )


def summary(rows):
    assert rows
    return {
        key: {
            field: (
                sum(x["arms"][key][field] for x in rows) / len(rows)
                if field in ("edit", "best_edit")
                else sum(x["arms"][key][field] for x in rows)
            )
            for field in rows[0]["arms"][key]
            if field != "ink"
        }
        for key in rows[0]["arms"]
    }


def compare(rows, pairs=PAIRS, seed=o.SEED):
    series = {}
    for a, b in pairs:
        key = a + "_" + b
        series[key] = {
            f: np.array(
                [r["arms"][a][f] - r["arms"][b][f] for r in rows], dtype=np.float64
            )
            for f in METRICS
        }
    rng = np.random.Generator(np.random.PCG64(seed))
    index = rng.integers(len(rows), size=(RESAMPLES, len(rows)))
    counts = np.stack([np.bincount(ix, minlength=len(rows)) for ix in index]).astype(
        float
    )
    results = {}
    for key, metrics in series.items():
        record = {}
        for name, delta in metrics.items():
            trial = counts @ delta / len(rows)
            interval = np.percentile(trial, [2.5, 97.5])
            record[name] = dict(
                estimate=float(delta.mean()),
                interval=interval.tolist(),
                wins=int(np.sum(delta > 0)),
                losses=int(np.sum(delta < 0)),
                ties=int(np.sum(delta == 0)),
            )
        results[key] = record
    return results


def aggregate(rows, pairs=PAIRS, seed=o.SEED, fits=o.FITS):
    result = {}
    for panel in o.PANELS:
        sample = [r for r in rows if r["panel"] == panel]
        assert [e["i"] for e in sample] == list(range(len(sample)))
        groups = {}
        for axis in ("category", "group", "clean"):
            for v in sorted(set(x[axis] for x in sample)):
                members = [x for x in sample if x[axis] == v]
                groups[axis + "/" + str(v)] = dict(
                    n=len(members), summary=summary(members)
                )
        result[panel] = dict(
            n=len(sample),
            summary=summary(sample),
            groups=groups,
            paired=compare(sample, pairs, seed),
            unchanged=Counter(
                (arm + "/" + mode)
                for x in sample
                for arm in fits
                for mode in ("other_q", "other_p")
                if x["arms"][arm]["ink"] == x["arms"][name(arm, mode)]["ink"]
            ),
        )
    return result


def decision(results, sizes):
    both = [results[p] for p in o.PANELS]
    short = results["additional"]["n"] < 256

    def above(row, pair, what="exact", level=0):
        return row["paired"][pair][what]["interval"][0] > level

    controls = {
        a: (
            not short
            and all(
                above(r, a + "_" + other)
                for r in both
                for other in ("lead", a + "/other_p", a + "/other_q")
            )
        )
        for a in o.FITS
    }
    gain = not short and all(above(row, "follow_jump") for row in both)
    quality = not short and all(
        above(r, "fold_follow", v, -0.02) for r in both for v in ("exact", "best_edit")
    )
    reduce = sizes["follow"]["draw"] / sizes["fold"]["draw"]
    h = results["historic"]["groups"]
    return dict(
        large_enough=not short,
        primary=controls["follow"],
        controls=controls,
        continuation=gain,
        head_ratio=reduce,
        full_ratio=sizes["follow"]["full"] / sizes["fold"]["full"],
        folded_quality=quality,
        replace=bool(quality and reduce >= 10),
        historical_new={
            a: h["group/absent_content_ink"]["summary"][a]["exact"] >= 15
            for a in o.FITS
        },
        historical_dispersed={
            a: h["group/distributed_ink"]["summary"][a]["exact"] >= 1 for a in o.FITS
        },
    )


def closed(pin, study=o, restore=r.restore, count=11):
    seal = study.read("seal", pin)
    data = study.read("write", seal["write"])
    assert data["fits"] == seal["fits"] and data["roster"] == seal["roster"]
    roster = o.read("roster", data["roster"])
    sizes = {}
    for arm, h in data["fits"].items():
        meta = study.read(arm, h)
        assert (
            meta["preflight"] == data["preflight"] and meta["roster"] == data["roster"]
        )
        study.file(meta, arm + ".safetensors")
        sizes[arm] = meta["parameters"]
    table = np.load(o.file(roster, "tiles.npy"), allow_pickle=False)
    bank = set(map(bytes, table))
    packets = {}
    with ZipFile(study.file(seal, "ink.zip")) as z:
        assert len(z.namelist()) == seal["archive_members"]
        for item in study.content(seal, "packets.gz"):
            ink = r.archive(z, item)
            assert c.digest(ink) == item["display"] and item["display"] not in packets
            packets[item["display"]] = ink
    assert len(packets) == seal["distinct"]
    inputs = {}
    counts = Counter()
    for (key, p, q), rec in zip(
        r.views(roster), study.content(data, "decisions.gz"), strict=True
    ):
        panel, i, mode = key["panel"], key["i"], key["mode"]
        arms = inputs.setdefault((panel, i), {})
        for a, out, raw in restore(rec, key, p, q, table, bank):
            assert packets[out["display"]] == raw
            arms[name(a, mode)] = (out, raw, p, q)
            counts[out["display"]] += 1
    n = sum(roster["panels"].values())
    assert (
        set(counts) == set(packets)
        and sum(counts.values()) == seal["outputs"] == n * count
    )
    assert len(inputs) == n and all(len(v) == count for v in inputs.values())
    assert data["presentations"] == seal["presentations"] == n * 3
    return inputs, bank, roster, sizes


def main(pin):
    t, bound = o.begin("result", o.path("seal"), o.R / "grade.py", *r.INTERNAL)
    inputs, bank, roster, sizes = closed(pin)
    print("complete original closure", len(inputs), flush=True)
    scores = assess(inputs, bank, roster)
    results = aggregate(scores)
    decision_record = decision(results, sizes)
    save(t, bound, pin, scores, results, sizes, decision_record)


def assess(inputs, bank, roster):
    overlaps = set().union(*map(set, roster["exposure"].values()))
    scores = []
    for source in o.content(roster, "targets.gz"):
        panel, i = source["panel"], source["i"]
        clean = (panel + "/" + str(i)) not in overlaps
        group = source["group"]
        alts = [
            tuple(r.units(b64decode(v, validate=True))) for v in source["alternatives"]
        ]
        answer = tuple(r.units(b64decode(source["canonical"], validate=True)))
        assert all(alts) and answer in alts
        arms = inputs.pop((panel, i))
        p, q = map(lambda raw: tuple(r.units(raw)), arms["lead"][-2:])
        ref_class = category(answer, p, q)
        if panel == "historic":
            assert {
                "absent_content_ink": "new",
                "single_span": "span",
                "distributed_ink": "dispersed",
            }[group] == ref_class
        record = dict(
            panel=panel,
            i=i,
            group=group,
            category=ref_class,
            clean=clean,
            target=c.digest(b"".join(answer)),
            alternatives=[c.digest(b"".join(v)) for v in alts],
            arms={},
        )
        for key, (rec, raw, p, q) in arms.items():
            record["arms"][key] = matches(
                tuple(r.units(raw)),
                rec,
                tuple(r.units(p)),
                tuple(r.units(q)),
                bank,
                answer,
                alts,
            )
        scores.append(record)
    assert not inputs
    assert all(
        sum(r["clean"] for r in scores if r["panel"] == p) == roster["clean"][p]
        for p in o.PANELS
    )
    return scores


def save(t, bound, pin, scores, results, sizes, decision_record, study=o, **extra):
    files = {"scores.gz": c.rows(study.W / "scores.gz", scores)}
    for panel, values in results.items():
        print(
            panel,
            {
                k: (v["exact"], v["any"], v["first4"], round(v["best_edit"], 4))
                for k, v in values["summary"].items()
            },
            flush=True,
        )
    print(decision_record, flush=True)
    study.publish(
        "result",
        t,
        bound,
        files=files,
        seal=pin,
        rows=len(scores),
        panels=results,
        parameters=sizes,
        decision=decision_record,
        seed=study.SEED,
        **extra,
        draws=RESAMPLES,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
