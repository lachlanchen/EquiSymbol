"""Rebuild the timed workload and recount every physical decision from saved replies."""

from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
import math
import sys
from time import perf_counter

import numpy as np

from research.glyph_law.replay import measure as m
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write


def fingerprint(reply):
    return sha256(json.dumps(reply, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signed(answer):
    return tuple((e.verb, e.begin, e.end, e.ink) for e in answer.decisions.events)


def compare(a, b):
    """An equal output bitmap alone does not establish identical decoder behavior."""
    aa, bb = signed(a), signed(b)
    ink = a.cells.fingerprint == b.cells.fingerprint
    first = next((i for i, (x, y) in enumerate(zip_longest(aa, bb)) if x != y), None)
    stop = a.stop == b.stop
    n = first if first is not None else len(aa)
    xy = list(zip(a.decisions.events[:n], b.decisions.events[:n], strict=True))
    return dict(
        exact=first is None and ink and stop,
        first=first,
        ink=ink,
        stop=stop,
        common=n,
        logp=max((abs(x.logp - y.logp) for x, y in xy), default=0.0),
        pointer=max((abs(x.address - y.address) for x, y in xy if x.address is not None), default=0.0),
    )


def check(row, route, index, idx, case):
    q = case.question
    assert (row["order"], row["i"], row["uid"]) == (index, idx, q.uid)
    assert 0 < row["seconds"] < 5400
    answer = m.record.read(q.page, row["reply"])
    assert m.record.write(q.page, answer) == row["reply"]
    n = len(answer.decisions.events)
    assert n <= q.limit
    if route == "ordinary":
        assert row["counts"] is None
    else:
        cost = row["counts"]
        assert cost["examined"] == n + int(answer.stop == "width")
        assert 1 <= cost["calls"] <= cost["examined"] <= cost["tentative"] <= 4 * cost["calls"]
        assert sum(e.begin is not None for e in answer.decisions.events) <= cost["copies"]
        assert 0 <= cost["drawings_repaired"] <= cost["examined"] - cost["copies"]
        repairs = cost["copies"] + cost["drawings_repaired"]
        assert repairs <= cost["calls"]
        assert 4 * cost["calls"] <= cost["examined"] + 3 * (repairs + 1)
        if not repairs:
            assert cost["calls"] == (cost["examined"] + 3) // 4
    return answer


def reduction(rows):
    return dict(
        n=len(rows),
        matches=sum(r["exact"] for r in rows),
        changed=sum(not r["ink"] for r in rows),
        different_program=sum(r["first"] is not None for r in rows),
        different_stop=sum(not r["stop"] for r in rows),
        common=sum(r["common"] for r in rows),
        max_logp=max(r["logp"] for r in rows),
        max_pointer=max(r["pointer"] for r in rows),
    )


def paired(workload, x):
    """Resample whole groups within each corpus, preserving their original frequency."""
    assert x.shape == (72,)
    rng = np.random.Generator(np.random.PCG64(8126010))
    sums = np.zeros(10000)
    lengths = np.zeros(10000, dtype=np.int64)
    units = {}
    for origin in ("opus", "flores", "transfer"):
        families = {}
        for row, value in zip(workload, x, strict=True):
            if row["corpus"] == origin:
                families.setdefault(row["family"], []).append(value)
        assert families
        if origin != "transfer":
            assert len(families) == 16 and all(len(v) == 2 for v in families.values())
        units[origin] = list(map(len, families.values()))
        indices = rng.integers(0, len(families), size=(10000, len(families)))
        sums += np.array(list(map(sum, families.values())))[indices].sum(1)
        lengths += np.array(units[origin])[indices].sum(1)
    assert sum(map(sum, units.values())) == 72
    return dict(
        seconds_saved_per_request=float(x.mean()),
        interval=np.percentile(sums / lengths, [2.5, 97.5]).tolist(),
        units=units,
    )


def answer_row(a):
    return dict(ink=a.cells.fingerprint, events=len(a.decisions.events), cells=len(a.cells), stop=a.stop)


def recount(arm, seal):
    started = perf_counter()
    m.base.src.bounds(8, False)
    if arm not in m.ARMS or len(seal) != 64:
        raise ValueError("Unknown writer or missing meter digest")
    root = m.LOCAL / arm
    target = m.PUBLIC / arm
    assert sha(target / "meter.json") == seal
    doc = read(target / "meter.json")
    bound = doc["binding"]
    m.base.limits(doc["cost"])
    binding, rows = m.roster(arm, bound["translations"], bound["retention"])
    assert bound == binding
    assert [r.address() for r in rows] == doc["workload"]
    assert m.shape(rows) == (doc["source_capacity"], doc["decisions"])
    assert m.base.fit.joules(doc["start"], doc["end"]) == doc["board_joules"]
    assert len(rows) == 72
    warm = list(load_rows(root / "warm.jsonl.gz", doc["warm"]))
    original = []
    release = []
    traces = []
    timing = {}
    per_pass = []
    for_clock = {}
    ordinary = []
    replay = []
    observed = iter(load_rows(root / "replies.jsonl.gz", doc["records"]))
    for n, (route, phase) in enumerate(zip(m.ORDER, doc["passes"], strict=True)):
        assert route == phase["route"]
        assert m.base.fit.joules(phase["start"], phase["end"]) == phase["board_joules"]
        trial = []
        cost = Counter()
        seconds = []
        for i, case in enumerate(rows):
            r = next(observed)
            a = check(r, route, n, i, case)
            if n == 0:
                original.append(a)
                delta = compare(a, case.batch)
                release.append(delta)
                traces.append(dict(i=i, release=answer_row(case.batch), batch=delta, passes=[]))
            diff = compare(original[i], a)
            traces[i]["passes"].append(
                dict(
                    seconds=r["seconds"],
                    reply=fingerprint(r["reply"]),
                    counts=r["counts"],
                    comparison=diff,
                    **answer_row(a),
                )
            )
            (ordinary if route == "ordinary" else replay).append(diff)
            seconds.append(r["seconds"])
            trial.append(diff)
            cost.update(r["counts"] or {})
        assert math.isclose(sum(seconds), phase["seconds"], abs_tol=1.0e-12, rel_tol=0)
        timing.setdefault(route, []).append(seconds)
        for_clock.setdefault(route, []).append(phase["seconds"])
        per_pass.append(
            dict(
                route=route,
                work=dict(cost),
                seconds=phase["seconds"],
                board_joules=phase["board_joules"],
                **reduction(trial),
            )
        )
    assert next(observed, None) is None
    warm_check = [
        compare(original[0], check(r, route, -1, 0, rows[0]))
        for r, route in zip(warm, m.ORDER[:2], strict=True)
    ]
    first = next((i for i, a in enumerate(original) if a.parts), None)
    edit = None
    if first is not None:
        (item,) = list(load_rows(root / "prefix.jsonl.gz", doc["prefix"]))
        assert item["index"] == first and item["used"] == min(4, len(original[first].parts))
        pair = [
            check(r, t, -2, first, rows[first])
            for r, t in zip(item["responses"], m.ORDER[:2], strict=True)
        ]
        assert all(len(r.decisions.events) <= rows[first].question.limit - item["used"] for r in pair)
        edit = dict(index=first, used=item["used"], comparison=compare(*pair))
    else:
        assert doc["prefix"] is None
    clocks = {route: float(np.median(t)) for route, t in for_clock.items()}
    speed = clocks["ordinary"] / clocks["replay"]
    local = {route: np.median(np.array(t), 0) for route, t in timing.items()}
    saving = paired(doc["workload"], local["ordinary"] - local["replay"])
    exact = all(r["exact"] for r in ordinary + replay + warm_check)
    current = exact and (edit is None or edit["comparison"]["exact"])
    preserved = all(r["exact"] for r in release)
    costs = [dict(i=i, **{k: float(t[i]) for k, t in local.items()}) for i in range(len(rows))]
    out = target / "result.json"
    if out.exists():
        raise FileExistsError(out)
    write(
        out,
        dict(
            arm=arm,
            meter=seal,
            warm=warm_check,
            release=reduction(release),
            ordinary=reduction(ordinary),
            replay=reduction(replay),
            prefix=edit,
            passes=per_pass,
            median_total=clocks,
            speed=speed,
            saving=saving,
            request_medians=costs,
            records=traces,
            same_singleton=current,
            release_identical=current and preserved,
            passed=current and speed > 1.25 and saving["interval"][0] > 0,
            verify_seconds=perf_counter() - started,
        ),
    )
    print("terminal", sha(out), arm, current, preserved, speed, saving["interval"], flush=True)


if __name__ == "__main__":
    recount(*sys.argv[1:])
