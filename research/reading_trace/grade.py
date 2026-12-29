"""Do selected source pixels agree with the actual locations of the answer?"""

import sys
import numpy as np
from research.document_eye import grade as old
from research.reading_glance import grade as views
from research.reading_glance.study import c, e, p, z
from . import study as t
from .study import g


def validate(case, native, record):
    ranks = {}
    for writer in t.WRITERS:
        assert set(case["writers"][writer]) == set(t.WAYS)
        for way, trace in case["writers"][writer].items():
            offsets, addresses = trace["offsets"], trace["addresses"]
            assert sorted(set(offsets)) == offsets
            assert sorted(set(addresses)) == addresses
            assert all(0 <= j < len(record["frames"]) for j in addresses)
            okay = trace["reason"] is None
            assert (
                len(trace["support"]) == len(addresses) == (len(offsets) if okay else 0)
            )
            positions = [i for i, v in enumerate(trace["support"]) if v >= 0.5]
            sites = [addresses[i] for i in positions]
            assert sites == trace["sites"]
            assert trace["rectangles"] == record["frames"][sites].tolist()
            assert trace["missing"] == [
                v for i, v in enumerate(offsets) if i not in positions
            ]
            assert trace["full"] == bool(okay and offsets and not trace["missing"])
            if way == "normal":
                ranks[writer] = (
                    (len(sites) / len(offsets), trace["log_mass"] / len(offsets))
                    if okay
                    else (-1.0, 0.0)
                )
    assert case["bank"] == native["bank"] and case["scores"] == native["scores"]
    assert case["chosen"] == ("guided" if ranks["guided"] > ranks["wide"] else "wide")


def observe(row, sites, positive, total):
    n = len(sites)
    h = int(positive[sites].sum()) if n else 0
    return dict(
        sites=n,
        hits=h,
        address=2 * h / max(1, total + n),
        missing=len(row.get("missing", ())),
        full=int(row.get("full", False)),
        returned=int(n > 0),
    )


def cases(freeze, written, grid):
    assert freeze["verified"]["responses"] == 1536
    assert (
        written["seal"] == freeze["glance"]
        and freeze["guide"] == written["guide"] == grid["seal"]
    )
    rows = list(c.consume(t.W / t.ROWS, freeze["files"][t.ROWS]))
    marks = list(c.consume(g.W / views.LEDGER, written["files"][views.LEDGER]))
    grid_rows = list(z.lines(grid, old.CHECKS))
    src, compact, units, native = g.enrollment(freeze["guide"])
    assert len(rows) == len(marks) == len(grid_rows) == len(units) == 256
    for i, (r, w, d, u) in enumerate(zip(rows, marks, grid_rows, units, strict=True)):
        assert r["source"] == w["source"] == d["source"] == u["sha"]
        assert i == r["index"] == w["index"] == d["index"] == u["index"]
    refs = old.truth(src, units)
    table, _ = old.a.names()
    grid_key = p.id_of("predict", "normal", "grid")
    with e.archive(compact, e.BANK) as bank:
        for i, (case, unit, proposed, score, baseline) in enumerate(
            zip(rows, units, native, marks, grid_rows, strict=True)
        ):
            rec, h = e.load(bank, i)
            assert h == case["bank"] and case["question"] == unit["ink"]
            validate(case, proposed, rec)
            doc = refs[i]
            expected = "".join(doc["answer"])
            assert c.digest(expected) == score["target"] == baseline["expected"]
            positive, details = old.sensor(rec, old.a.sites(table, doc), unit)
            total = details["foreground"]
            addr = {
                "grid": observe(
                    {}, proposed["emitted"][grid_key]["sites"], positive, total
                )
            }
            assert (
                abs(addr["grid"]["address"] - baseline["grades"][grid_key]["address"])
                < 1e-14
            )
            replies = {}
            for writer in t.WRITERS:
                for way in t.WAYS:
                    trace = case["writers"][writer][way]
                    addr[writer + "/" + way] = observe(
                        trace, trace["sites"], positive, total
                    )
                replies[writer] = {
                    k: score["arms"][writer][k]
                    for k in ("normalized", "lcs", "status", "stopped", "seconds")
                }
            chosen = case["chosen"]
            both = score["arms"]["wide"]["seconds"] + score["arms"]["guided"]["seconds"]
            extra = case["setting"] + sum(
                case["writers"][key]["normal"]["seconds"] for key in t.WRITERS
            )
            replies["chosen"] = dict(replies[chosen], seconds=both + extra)
            yield dict(
                index=i,
                source=case["source"],
                positive=total,
                addresses=addr,
                chosen=chosen,
                replies=replies,
                same=case["same"],
                agree=score["agree"],
                alignment_seconds=extra,
            )


def compare(x, y, draws):
    delta = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return dict(
        change=float(delta.mean()),
        limits=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def summarize(rows):
    n = len(rows)
    draws = np.random.Generator(np.random.PCG64(t.SEED)).integers(0, n, (10000, n))

    def vector(group, key, k):
        return [r[group][key][k] for r in rows]

    summary = {}
    for key in rows[0]["addresses"]:
        counts = {
            k: sum(vector("addresses", key, k))
            for k in ("sites", "hits", "returned", "missing", "full")
        }
        summary[key] = dict(
            **counts,
            mean_address_f1=float(np.mean(vector("addresses", key, "address"))),
        )
    pairs = {}
    for writer in t.WRITERS:
        left = vector("addresses", writer + "/normal", "address")
        pairs[writer] = {
            key: compare(left, vector("addresses", key, "address"), draws)
            for key in ("grid", writer + "/uniform", writer + "/other_q")
        }
    reading = {}
    for key in (*t.WRITERS, "chosen"):
        part = [r["replies"][key] for r in rows]
        full = [
            bool(
                r["addresses"][(r["chosen"] if key == "chosen" else key) + "/normal"][
                    "full"
                ]
            )
            for r in rows
        ]
        hit = [v["normalized"] for v in part]
        reading[key] = dict(
            normalized=sum(hit),
            lcs=float(np.mean([v["lcs"] for v in part])),
            full=sum(full),
            exact_given_full=sum(w and h for w, h in zip(full, hit, strict=True)),
            errors_given_full=sum(w and not h for w, h in zip(full, hit, strict=True)),
            stopped=sum(d["stopped"] for d in part),
            caps=sum(d["status"] == "length" or d["status"] == "cap" for d in part),
            seconds=sum(d["seconds"] for d in part),
        )
    selection = {
        key: {
            k: compare(vector("replies", "chosen", k), vector("replies", key, k), draws)
            for k in ("normalized", "lcs")
        }
        for key in t.WRITERS
    }
    failure = [
        r for r in rows if not any(r["replies"][k]["normalized"] for k in t.WRITERS)
    ]

    def supported(r):
        return all(r["addresses"][k + "/normal"]["full"] for k in t.WRITERS)

    errors = dict(
        all=len(failure),
        agreed=sum(r["agree"] for r in failure),
        both_full=sum(supported(r) for r in failure),
        same=sum(r["same"] for r in failure),
        same_and_both_full=sum(r["same"] and supported(r) for r in failure),
    )
    return dict(
        n=n,
        positives=sum(r["positive"] for r in rows),
        addresses=summary,
        paired_address=pairs,
        answers=reading,
        paired_answers=selection,
        guided_chosen=sum(r["chosen"] == "guided" for r in rows),
        shared_misses=errors,
        decision=dict(
            address_gain=all(v["limits"][0] > 0 for v in pairs["wide"].values()),
            replace_wide=all(
                v["limits"][0] > 0
                for block in selection.values()
                for v in block.values()
            ),
        ),
    )


def main(freeze_pin, grade_pin, grid_pin):
    tick, b = t.start(
        "result",
        t.R / "grade.py",
        t.path("freeze"),
        g.path("result"),
        z.path("result"),
        z.R / "atlas.py",
        z.R / "correspond.py",
    )
    freeze = t.read("freeze", freeze_pin)
    written = g.read("result", grade_pin)
    grid = z.read("result", grid_pin)
    rows = list(cases(freeze, written, grid))
    report = summarize(rows)
    files = {t.SCORES: c.rows(t.W / t.SCORES, rows)}
    print(report["decision"], flush=True)
    t.publish(
        "result",
        tick,
        b,
        files=files,
        freeze=freeze_pin,
        glance=grade_pin,
        grid=grid_pin,
        seed=t.SEED,
        draws=10000,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
