"""Compare Local against the existing CPU archive and independently check decisions."""

from collections import Counter
import sys
from itertools import islice
from zipfile import ZipFile

import numpy as np
from research.stream_camera import seal as cc
from . import emit as e, study as s
from .study import c


def check_optical(raw, links, hole, counts):
    records = np.frombuffer(raw, "<i4").reshape(-1, 7)
    labels, penalty = records[:, :3], records[:, 3:]
    grid = (labels[:, 0] >= 96) & (labels[:, 0] != hole)
    assert np.all(labels[grid] >= 96) and np.all(labels[grid] < 8288)
    # emit.capture appends (-1,0,0,0,0,0,0) after each line.
    end = labels[:, 0] == -1
    fixed = ~(grid | end)
    assert not np.any(records[end, 1:])
    assert np.all(labels[grid] != hole)
    assert np.all(labels[fixed] == labels[fixed, :1])
    assert np.all(penalty >= 0) and not np.any(penalty[~grid])
    assert np.all((labels[:, 0] == -1) | (labels[:, 0] > 0))
    if len(labels):
        assert labels[-1, 0] == -1
    counts["lines"] += int((labels[:, 0] == -1).sum())
    counts["positions"] += int((labels[:, 0] > 0).sum())
    counts["grid"] += int(grid.sum())
    limits = np.flatnonzero(np.diff(np.r_[False, grid, False]))
    counts["blocks"] += len(limits) // 2
    if not len(limits):
        return
    for j, mode in enumerate(("forward", "backward"), 1):
        changed = grid & (labels[:, j] != labels[:, 0])
        costs = penalty[:, 2 * j - 2 : 2 * j].sum(1)
        assert not costs[~changed].any()

        def reward(tt):
            z = tt.astype(np.int64) - 96
            i, r = (z[:-1], z[1:]) if j == 1 else (z[1:], z[:-1])
            ix = grid[1:] & grid[:-1]
            key = (i * 8192 + r)[ix]
            pick = np.searchsorted(links.keys, key)
            weights = np.where(links.keys[pick] == key, links.values[pick], 0)
            out = np.zeros(len(z), np.int64)
            out[:-1][ix] = weights
            return out

        values = reward(labels[:, j]) - reward(labels[:, 0]) - costs
        gains = np.add.reduceat(np.r_[values, 0], limits)[::2]
        edits = np.add.reduceat(np.r_[changed, False], limits)[::2]
        assert np.all(gains >= 0) and np.array_equal(gains > 0, edits > 0)
        counts[mode + "_changes"] += int(changed.sum())
        counts[mode + "_units"] += int(gains.sum())


def main(pin):
    release = s.read("read", pin)
    cpu, _, prior = s.anchor()
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        *e.bindings(release["training"], prior),
        c.check(s.path("read"), pin),
        cc.s.R / "seal.py",
    )
    fit = s.read("fit", release["training"])
    links = e.Links.load(s.W / e.fit.TABLE, fit["files"][e.fit.TABLE], 8192)
    docs = e.e.records(s.hx.ROSTER)
    table = e.hx.sheets.read(s.hx.read("sheets", release["sheets"]), docs, rebuild=True)
    assert release["sheets"] == prior["sheets"] and fit["optics"] == cpu["optics"]
    previous = iter(s.hx.rows(cpu, "cpu.jsonl.gz"))
    rows = iter(s.rows(release, e.LOG))
    proof = Counter()
    anchors = pictures = 0
    with ZipFile(s.file(release, e.ZIP)) as z:
        check = cc.Packets(z)
        bank = cc.bank()
        for row, ((swapped, idx), request) in enumerate(e.schedule(docs, table)):
            group = list(islice(rows, 3))
            assert [v["method"] for v in group] == [
                s.ARMS[(k + row) % 3] for k in range(3)
            ]
            local = next(v for v in group if v["method"] == "local")
            traces = local["traces"]
            names = (
                ({local["source"]} | set(local["questions"]))
                if local["arm"] == "stream"
                else {local["source"]}
            )
            assert set(traces) == names
            for key in traces.values():
                check_optical(check(key), links, fit["literal"], proof)
                pictures += 1
            for rec in group:
                assert (
                    rec["displaced"] == swapped
                    and rec["read"] == idx
                    and rec["traces"] == traces
                )
                check.run(request, rec, bank)
                for a, d in zip(rec["events"], local["events"], strict=True):
                    assert (a["stop"], a.get("cuts"), a.get("query_cuts")) == (
                        d["stop"],
                        d.get("cuts"),
                        d.get("query_cuts"),
                    )
            if local["arm"] == "typed":
                old = next(previous)
                assert (
                    local["view"],
                    local["source"],
                    local["position"],
                    local["displaced"],
                ) == (old["view"], old["source"], old["ordinal"], old["displaced"])
                for v, w in zip(local["events"], old["turns"], strict=True):
                    assert v["stop"] == w["stop"]
                    if w["complete"]:
                        assert [
                            v[k]["sha"] for k in ("original", "answer", "page")
                        ] == w["complete"]
                    anchors += 1
        assert next(previous, None) is None and next(rows, None) is None
        assert (
            len(z.infolist()) == release["blobs"] == len(check.keys)
            and set(z.namelist()) == check.keys
        )
        counts = check.n
    assert pictures == release["search"]["pictures"]
    assert all(v == release["search"].get(k, 0) for k, v in proof.items())
    assert counts["sessions"] == e.TOTAL and anchors == 2048
    assert counts["complete"] + counts["unavailable"] == e.TOTAL * 2
    assert counts["answered_pixels"] == 2 * counts["complete"]
    assert all(counts[k] == v for k, v in release["traffic"].items())
    assert sum(r.stat().st_size for r in s.W.glob("*")) < 5 << 30
    s.finish(
        "seal",
        t,
        b,
        read=pin,
        counts=counts,
        pictures=pictures,
        proof=dict(proof),
        cpu_matches=anchors,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
