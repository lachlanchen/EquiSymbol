"""Reopen the real observations, check every picture, and resample documents."""

from collections import defaultdict
from zipfile import ZipFile
import sys
import numpy as np
from research.ink_span import seal, clock_check, clock, read as ancestry, panels
from research.whole_intervals import grade, read
from . import study as a
from .study import s, w, c

SEED = 20270108


def identity(x):
    return tuple(x[k] for k in ("corpus", "i", "j", "face", "source"))


def gap(first, second):
    assert set(first) == set(second)
    drift = abs((first["score"] or 0) - (second["score"] or 0))
    return dict(
        same=all(first[k] == second[k] for k in first if k != "score"),
        pixels=all(first[k] == second[k] for k in ("eqg", "png", "status")),
        positions=all(
            first[k] == second[k] for k in ("passage", "question", "cuts", "span")
        ),
        drift=drift,
    )


def tally(records):
    return dict(
        n=len(records),
        max_drift=max(y["drift"] for y in records),
        nonidentical=sum(y["drift"] != 0 for y in records),
        **{k: sum(y[k] for y in records) for k in ("same", "pixels", "positions")},
    )


def measure(times, ref, draw):
    num = np.asarray(ref, dtype=float).reshape(-1, 4).sum(1)
    den = np.asarray(times, dtype=float).reshape(-1, 4).sum(1)
    assert num.shape == den.shape and (num > 0).all() and (den > 0).all()
    boot = num[draw].sum(1) / den[draw].sum(1)
    return dict(
        total=float(den.sum()),
        median=float(np.median(times)),
        baseline=float(num.sum()),
        estimate=float(num.sum() / den.sum()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def device(record):
    v = [k.get("boards", [{}])[0].get("uuid") for k in record["boundary"]]
    return v[0] if all(v) and len(set(v)) == 1 else None


def verify(bank, ledger, where, expected, baseline, flags):
    arrays = defaultdict(list)
    times = defaultdict(list)
    dest = defaultdict(list)
    values = c.consume(where / "outputs.gz", ledger["ledger"])
    with ZipFile(c.check(where / "outputs.zip", ledger["png_eqg"])) as stored:
        for rec, (arm, event, cycle) in zip(values, expected, strict=True):
            reply = rec["reply"]
            assert (
                rec["arm"] == arm
                and rec["event"] == event
                and rec.get("cycle") == cycle
            )
            assert rec["seconds"] > 0
            img = panels.photo(bank, event["source"])
            seal.recover(img, reply, stored)
            method = event.get("view", "normal")
            label = identity(event)
            old = baseline[label + (method,)]
            info = gap(old, reply)
            arrays[arm].append(info)
            if cycle is not None:
                official = flags[label]
                assert (
                    official["png"] == old["png"] and official["sequence"] == old["eqg"]
                )
                times[arm, cycle].append(rec["seconds"])
                dest[arm, cycle].append(official["exact"] if info["same"] else None)
    assert sum(len(x) for x in arrays.values()) == ledger["n"]
    return {k: tally(v) for k, v in arrays.items()}, times, dest


def main(pin):
    t, b = a.begin(
        "result",
        a.path("calls"),
        a.R / "check.py",
        s.R / "clock_check.py",
        s.R / "seal.py",
        s.file("cost"),
        w.path("result"),
        w.path("vision"),
        w.path("closed"),
        w.path("recount"),
        a.A / "plan.json",
    )
    d = a.check("calls", pin)
    plan = c.read(a.A / "plan.json", d["plan"])
    old = s.load("cost", a.OLD)
    big, provenance = clock_check.verify("plane", old["plane"])
    prior = list(c.consume(s.A / "calls.jsonl.gz", old["items"]))
    proof = w.read("recount", d["proof"])
    result = w.read("result", proof["result"])
    vision = w.read("vision", w.read("closed", result["closed"])["vision"])
    assert d["fit"] == vision["whole"] and proof["matched"]
    meta = s.load("panels", vision["roster"])
    requests, warm = clock.sample(meta)
    assert big["warming_image"] == warm == d["warm"]
    order = plan["arms"]
    assert len(requests) == len(provenance) == len(prior) == 128
    for src, x, y in zip(requests, provenance, prior, strict=True):
        assert all(x[k] == y[k] == v for k, v in src.items())
        assert x["seconds"] == y["plane_s"] and x["png"] == y["plane_png"]
    baseline = {
        identity(x) + (x["view"],): x["reply"]
        for x in c.consume(read.LEDGER, vision["ledger"])
        if x["arm"] == "whole"
    }
    c.check(read.OUTPUT, vision["pictures"])
    labels = {
        identity(x): x["outputs"]["whole_normal"]
        for x in c.consume(grade.FLAGS, result["observations"])
    }
    assert len(baseline) == 3300 and len(labels) == 1100
    expected = []
    for j in range(3):
        at = j % len(order)
        expected.extend((k, r, j) for k in order[at:] + order[:at] for r in requests)
    assert [k for k, _, _ in expected[::128]] == d["order"]
    full = (
        (k, r, None) for k in order[1:] for r in ancestry.sequence(panels.sheets(meta))
    )
    with ZipFile(c.check(panels.PHOTOS, meta["archive"])) as images:
        hot, ledger, success = verify(
            images, d["measured"], a.W / "timing", expected, baseline, labels
        )
        test, _, _ = verify(images, d["test"], a.W / "test", full, baseline, labels)
    plane = [x["plane_s"] for x in prior]
    middle = {}
    for k in order:
        totals = [sum(ledger[k, j]) for j in range(3)]
        assert np.allclose(totals, d["elapsed"][k], rtol=1e-14, atol=0)
        middle[k] = sorted(range(3), key=lambda i: totals[i])[1]
    reference = ledger["base", middle["base"]]
    status = {}
    sample = np.random.default_rng(SEED).integers(0, 16, (2, 10000, 16))
    draws = [sample[0], sample[1], np.concatenate((sample[0], sample[1] + 16), axis=1)]
    for k in order:
        j = middle[k]
        elapsed = ledger[k, j]
        full_equivalence = hot[k]["same"] == 384 and (
            k == "base" or test[k]["same"] == 3300
        )
        same_board = bool(
            device(big["hot"])
            and all(device(m) == device(big["hot"]) for m in d["meters"][k])
        )
        metrics = {}
        for corpus, indices in zip(["novels", "exams", "all"], draws, strict=True):
            mask = [
                i
                for i, v in enumerate(requests)
                if corpus == "all" or v["corpus"] == corpus
            ]
            times = [elapsed[i] for i in mask]
            metrics[corpus] = dict(
                vs_plane=measure(times, [plane[i] for i in mask], indices),
                vs_base=measure(times, [reference[i] for i in mask], indices),
                hits=sum(success[k, j][i] for i in mask) if full_equivalence else None,
                plane_hits=sum(prior[i]["plane"] for i in mask),
            )

        def interval(target):
            return min(metrics[k]["vs_" + target]["interval"][0] for k in panels.SIZES)

        status[k] = dict(
            middle=j,
            metrics=metrics,
            equivalent=full_equivalence,
            same_device=same_board,
            option=k != "base" and full_equivalence and interval("base") > 1,
            speed_100=full_equivalence
            and same_board
            and proof["qualified"]
            and interval("plane") > 100,
            joules=d["meters"][k][j]["joules"],
        )
        print(k, hot[k], test.get(k), metrics["all"], flush=True)
    assert status["base"]["equivalent"]
    a.release(
        "result",
        t,
        b,
        calls=pin,
        proof=d["proof"],
        decision=proof["result"],
        primary=plan["primary"],
        qualified=proof["qualified"],
        prior=a.OLD,
        trial=d["trial"],
        tests=test,
        clocks=hot,
        metrics=status,
        seed=SEED,
        replicates=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
