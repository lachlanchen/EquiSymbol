"""Recover all answer images from source, close every comparison, pair whole passages."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
import numpy as np
from research.ink_span import clock, clock_check, panels, read, seal
from research.late_cuts.check import device, identity, gap, tally, measure
from research.united_reading import seal as both
from research.whole_intervals import read as single
from . import study as a
from .study import s, w, c, u

SEED = 20270112


def baseline(batch):
    before = a.previous.check("result", a.PROOF)
    proof = w.read("recount", before["proof"])
    assert proof["matched"] and proof["result"] == u.ORIGINALS[0]
    outcome = w.read("result", proof["result"])
    vision = w.read("vision", w.read("closed", outcome["closed"])["vision"])
    assert vision["whole"] == a.b.WHOLE and vision["roster"] == batch["roster"]
    c.check(single.OUTPUT, vision["pictures"])
    original = {
        identity(e) + (e["view"],): e["reply"]
        for e in c.consume(single.LEDGER, vision["ledger"])
        if e["arm"] == "whole"
    }
    verified = u.read("recount", batch["recount"])
    assert verified["verified"]
    grades = u.read("result", verified["result"])
    _, source = both.closure(grades["seal"])
    assert source["transfer"] == a.read("calibration", batch["calibration"])["transfer"]
    second = {
        identity(e) + (e["view"],): e["arms"]["transfer"]
        for e in both.ingest(source, "interval.gz")
    }
    flags = {
        identity(r): r["exact"]
        for r in c.consume(u.W / "quote-results.gz", grades["evaluations"]["interval"])
    }
    assert (
        original.keys() == second.keys()
        and len(original) == 3300
        and len(flags) == 1100
    )
    return (
        dict(whole=original, transfer=second),
        flags,
        dict(whole=proof["qualified"], transfer=grades["passed"]),
    )


def replay(meta, warm):
    old = s.load("cost", a.previous.OLD)
    big, rows = clock_check.verify("plane", old["plane"])
    answers = list(c.consume(s.A / "calls.jsonl.gz", old["items"]))
    questions, used = clock.sample(meta)
    assert used == warm == big["warming_image"]
    assert len(questions) == len(rows) == len(answers) == 128
    for info, raw, time in zip(questions, rows, answers, strict=True):
        assert all(raw[k] == time[k] == v for k, v in info.items())
        assert raw["png"] == time["plane_png"] and raw["seconds"] == time["plane_s"]
    return questions, big, answers


def events(requests):
    for cycle in range(3):
        for arm in a.ARM[cycle:] + a.ARM[:cycle]:
            for q in requests:
                yield arm, q, cycle


def verify(bank, state, ledger, base, requests, sheets):
    record = {}
    observed = []
    times = defaultdict(list)
    root = a.W / state
    for name, key in ledger["files"].items():
        c.check(root / name, key)
    live = set()
    with ZipFile(root / "responses.zip") as z:
        for file, expected in (
            ("times.gz", events(requests)),
            (
                "checks.gz",
                ((k, ev, None) for k in a.ARM for ev in read.sequence(sheets)),
            ),
        ):
            groups = defaultdict(list)
            routes = defaultdict(Counter)
            bycycle = defaultdict(Counter)
            misses = {}
            for r, (k, event, cycle) in zip(
                c.consume(root / file, ledger["files"][file]), expected, strict=True
            ):
                assert r["arm"] == k and event == r["event"] and r.get("cycle") == cycle
                reply = r["reply"]
                page = panels.photo(bank, event["source"])
                seal.recover(page, reply, z)
                live.update(
                    reply[ext] + "." + ext for ext in ("png", "eqg") if reply[ext]
                )
                ref = base[identity(event) + (event.get("view", "normal"),)]
                info = gap(ref, reply)
                if not info["same"]:
                    misses.setdefault(
                        k, dict(event=event, actual=reply, expected=ref, cycle=cycle)
                    )
                route = r["trace"]["route"]
                routes[k][route] += 1
                if route in ("first", "close"):
                    value = r["trace"]["gap"]
                    assert k == "recheck" and (
                        (value is None or value > ledger["threshold"])
                        == (route == "first")
                    )
                if cycle is not None:
                    bycycle[k, cycle][route] += 1
                    assert r["seconds"] > 0
                    times[k, cycle].append(r["seconds"])
                    observed.append(k)
                groups[k].append(info)
            record[file] = {
                k: tally(v)
                | dict(
                    routes=routes[k],
                    failure=misses.get(k),
                    cycle=[dict(bycycle[k, j]) for j in range(3)]
                    if file == "times.gz"
                    else None,
                )
                for k, v in groups.items()
            }
        assert live == set(z.namelist()) and len(live) == ledger["assets"]
    assert observed[::128] == ledger["trace"]
    assert sum(record["times.gz"][k]["n"] for k in a.ARM) == ledger["clock"] == 1152
    assert sum(record["checks.gz"][k]["n"] for k in a.ARM) == ledger["checks"] == 9900
    return record, times


def samples():
    # Draw the two constituent collections together and preserve their sizes.
    rng = np.random.Generator(np.random.PCG64(SEED))
    s0, s1 = rng.integers(0, 16, (2, 10000, 16))
    return dict(novels=s0, exams=s1, all=np.concatenate((s0, s1 + 16), axis=1))


def summarise(state, ledger, records, times, big, prior, labels, questions, eligible):
    chosen = {}
    for k in a.ARM:
        costs = [sum(times[k, j]) for j in range(3)]
        assert np.allclose(costs, ledger["elapsed"][k], rtol=1e-13, atol=0)
        chosen[k] = sorted(range(3), key=lambda j: costs[j])[1]
    pooled = times["concurrent", chosen["concurrent"]]
    exact = "whole" if state == "whole" else "transfer_normal"
    hits = [labels[identity(q)][exact] for q in questions]
    assert all(
        bool(r["plane"]) == bool(labels[identity(q)]["plane"])
        for q, r in zip(questions, prior, strict=True)
    )
    board = device(big["hot"])
    table = {}
    for k in a.ARM:
        j = chosen[k]
        current = times[k, j]
        same = (
            records["times.gz"][k]["same"] == 384
            and records["checks.gz"][k]["same"] == 3300
        )
        rotated = ledger["meters"][k]
        verified = bool(board and all(device(m) == board for m in rotated))
        metrics = {}
        for key, draw in samples().items():
            mask = [
                i for i, q in enumerate(questions) if key == "all" or q["corpus"] == key
            ]
            assert len(mask) == draw.shape[1] * 4
            for start in range(0, len(mask), 4):
                assert (
                    len(
                        {
                            (questions[i]["corpus"], questions[i]["i"])
                            for i in mask[start : start + 4]
                        }
                    )
                    == 1
                )
            values = [current[i] for i in mask]
            metrics[key] = dict(
                reads=len(mask),
                hits=sum(hits[i] for i in mask) if same else None,
                plane_hits=sum(prior[i]["plane"] for i in mask),
                speed=measure(values, [prior[i]["plane_s"] for i in mask], draw),
                advantage=measure(values, [pooled[i] for i in mask], draw),
                per_second=len(values) / sum(values),
                mean_ms=1000 * sum(values) / len(values),
                p95_ms=float(np.quantile(values, 0.95) * 1000),
            )
        optional = (
            k != "concurrent"
            and same
            and all(
                device(m) == device(ledger["meters"]["concurrent"][0]) for m in rotated
            )
            and bool(device(rotated[0]))
            and metrics["all"]["advantage"]["interval"][0] > 1.0
        )
        fast = (
            verified
            and same
            and all(metrics[key]["speed"]["interval"][0] > 100 for key in panels.SIZES)
        )
        quality = (
            eligible
            and same
            and all(
                metrics[key]["hits"] >= metrics[key]["plane_hits"]
                for key in panels.SIZES
            )
        )
        table[k] = dict(
            complete=same,
            board=verified,
            metrics=metrics,
            left_over_100=fast,
            accuracy=quality,
            qualified_100=fast and quality,
            optional=optional,
            middle=j,
            joules=rotated[j]["joules"],
            prior_joules=big["hot"]["joules"],
        )
        print(
            state,
            k,
            records["checks.gz"][k]["same"],
            metrics["all"]["speed"],
            "optional",
            optional,
            "joint",
            fast and quality,
            flush=True,
        )
    return table


def main(pin):
    t, b = a.begin(
        "result",
        a.path("calls"),
        a.path("calibration"),
        a.R / "check.py",
        a.previous.R / "check.py",
        a.previous.path("result"),
        u.R / "seal.py",
        u.R / "release.py",
        u.path("result"),
        u.path("seal"),
        u.path("write"),
        u.path("recount"),
        w.path("recount"),
        w.path("result"),
        w.path("closed"),
        w.path("vision"),
        s.file("cost"),
        s.R / "clock_check.py",
        s.R / "seal.py",
        s.R / "panels.py",
        s.R / "clock.py",
        s.R / "read.py",
    )
    batch = a.read("calls", pin)
    meta = s.load("panels", batch["roster"])
    sheets = panels.sheets(meta)
    requests, big, prior = replay(meta, batch["warm"])
    baselines, labels, eligible = baseline(batch)
    report = {}
    with ZipFile(c.check(panels.PHOTOS, meta["archive"])) as bank:
        for state in a.STATE:
            d = batch["observations"][state]
            records, times = verify(bank, state, d, baselines[state], requests, sheets)
            metrics = summarise(
                state, d, records, times, big, prior, labels, requests, eligible[state]
            )
            report[state] = dict(
                records=records,
                table=metrics,
                threshold=d["threshold"],
                eligible=eligible[state],
            )
    a.emit(
        "result",
        t,
        b,
        calls=pin,
        calibration=batch["calibration"],
        previous=a.PROOF,
        recount=batch["recount"],
        plane=a.previous.OLD,
        states=report,
        seed=SEED,
        samples=10000,
        primary="recheck",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
