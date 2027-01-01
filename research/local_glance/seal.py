"""Close the entire packet set and replay the earlier line decisions first."""

from collections import Counter
from itertools import islice
from zipfile import ZipFile
import sys
import numpy as np
from research.stream_camera import seal as cc
from . import emit as p, study as s
from .study import c, gl


def hits(x):
    return [
        {k: v for k, v in z.items() if k not in ("seconds", "probability")}
        for z in x["events"]
    ]


def inspect(raw, hole, proof):
    trace = np.frombuffer(raw, dtype="<i4").reshape(-1, 5)
    cols = trace[:, :3]
    assert ((cols > 0) & (cols < gl.EXT + gl.N)).all()
    idx = np.flatnonzero(trace[:, 3] >= 0)
    off = trace[:, 3] < 0
    assert ((trace[off, 3:]) == -1).all() and np.all(cols[off, :] == cols[off, :1])
    assert (trace[idx, 4] >= 2).all() and (trace[idx, 4] < gl.N).all()
    assert (cols[idx] >= gl.EXT).all() and (cols[idx] != hole).all()
    np.testing.assert_array_equal(trace[idx, 3], np.roll(idx, -1))
    proof["pictures"] += 1
    proof["looks"] += len(idx)
    proof["moved"] += len(idx) if len(idx) > 1 else 0
    proof["look_changes"] += int((cols[:, 1] != cols[:, 0]).sum())
    proof["shift_changes"] += int((cols[:, 2] != cols[:, 0]).sum())


def main(pin):
    t, b = s.start(
        "seal",
        s.R / "seal.py",
        *p.dependencies(),
        cc.s.R / "seal.py",
        c.check(s.path("read"), pin),
    )
    raw = s.read("read", pin)
    original = s.prior.read("read", s.OLD)
    assert raw["model"] == original["model"] and raw["fonts"] == p.fonts.sources()
    assert s.prior.read("check", s.CHECK)["selection"] == "dense"
    previous = (
        x for x in s.prior.rows(original, p.earlier.LOG) if x["method"] == "dense"
    )
    current = iter(s.rows(raw, p.LOG))
    rep = Counter()
    groups = Counter()
    checks = {}
    faces = {}
    hole = s.line.read("fit", s.prior.GRAPH)["literal"]
    drift = 0.0
    with ZipFile(s.file(raw, p.ZIP)) as z:
        bank = cc.bank()
        valid = cc.Packets(z)
        for i, (g, other, idx, req) in enumerate(p.schedule(faces, True)):
            samples = list(islice(current, len(gl.MODES)))
            assert [r["method"] for r in samples] == [
                gl.MODES[(i + j) % 3] for j in range(3)
            ]
            base = next(r for r in samples if r["method"] == "dense")
            traces = base["traces"]
            assert set(traces) == {
                c.digest(v) for v in (req[3], *req[4]) if isinstance(v, bytes)
            }
            for digest in traces.values():
                inspect(valid(digest), hole, checks.setdefault(g, Counter()))
            for a in samples:
                assert (a["group"], a["displaced"], a["read"], a["traces"]) == (
                    g,
                    other,
                    idx,
                    traces,
                )
                valid.run(req, a, bank)
                groups[g] += 1
                for one, two in zip(a["events"], base["events"], strict=True):
                    if one["stop"] == two["stop"] == "complete":
                        assert (
                            one["cuts"] == two["cuts"]
                            and one["query_cuts"] == two["query_cuts"]
                        )
            if g != "transfer":
                before = next(previous)
                for name in (
                    "id",
                    "group",
                    "position",
                    "view",
                    "source",
                    "questions",
                    "read",
                    "displaced",
                    "arm",
                ):
                    assert before[name] == base[name]
                assert hits(before) == hits(base), (g, i)
                for a, d in zip(before["events"], base["events"], strict=True):
                    drift = max(
                        drift, abs(d.get("probability", 0) - a.get("probability", 0))
                    )
                rep[g] += 2
        assert next(previous, None) is None and next(current, None) is None
        assert (
            set(z.namelist()) == valid.keys
            and len(valid.keys) == len(z.infolist()) == raw["blobs"]
        )
        counts = valid.n
    assert (
        counts["sessions"] == p.SESSIONS
        and counts["complete"] + counts["unavailable"] == 2 * p.SESSIONS
    )
    assert (
        counts["answered_pixels"] == 2 * counts["complete"]
        and counts["quoted"] + counts["learned"] == counts["complete"]
    )
    assert (
        all(counts[k] == v for k, v in raw["traffic"].items())
        and faces == raw["fallback"]
    )
    assert groups == {k: v * 6 for k, v in p.GROUPS.items()} and rep == {
        k: v * 4 for k, v in p.earlier.GROUPS.items()
    }
    for g, num in checks.items():
        assert all(raw["search"][g].get(k, 0) == v for k, v in num.items())
    s.save(
        "seal",
        t,
        b,
        read=pin,
        sessions=groups,
        baseline=rep,
        drift=drift,
        counts=counts,
        checks=checks,
        full_comparisons=sum(v["looks"] for v in checks.values()) * 2,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
