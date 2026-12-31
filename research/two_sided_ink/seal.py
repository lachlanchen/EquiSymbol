"""Read every returned stream and verify all cases before opening the gold labels."""

from collections import Counter
from itertools import islice
from zipfile import ZipFile
import sys
import numpy as np
from research.stream_camera import seal as cc
from . import emit as p, study as s
from .study import c


def inspect(raw, hole, tally):
    values = np.frombuffer(raw, "<i4").reshape(-1, 9)
    ids = values[:, :5]
    cost = values[:, 5:]
    edge = ids[:, 0] == -1
    if len(ids):
        assert edge[-1]
    movable = (ids[:, 0] >= 96) & (ids[:, 0] != hole)
    stay = ~(movable | edge)
    assert not values[edge, 1:].any()
    assert np.all(ids[stay, :] == ids[stay, :1])
    assert np.all((ids[~edge] > 0) & (ids[~edge] < 8288))
    assert np.all(ids[movable] >= 96) and np.all(ids[movable] != hole)
    assert np.all((0 <= cost) & (cost <= p.lens.LIMIT))
    assert not np.any(cost[ids[:, 1:] == ids[:, :1]])
    assert not np.any(cost[~movable])
    tally["lines"] += int(edge.sum())
    tally["grid"] += int(movable.sum())
    for j, k in enumerate(p.MODES):
        changes = ids[movable, j + 1] != ids[movable, 0]
        tally[k + "_moves"] += int(changes.sum())
        if k != "forward":
            assert np.all(cost[movable, j][changes] < p.lens.LIMIT)


def main(pin):
    raw = s.read("read", pin)
    t, b = s.begin(
        "seal", *p.dependencies(), cc.s.R / "seal.py", c.check(s.path("read"), pin)
    )
    cursor = iter(s.rows(raw, p.LOG))
    proof = Counter()
    sessions = Counter()
    graph = p.old.s.read("fit", s.GRAPH)
    with ZipFile(s.file(raw, p.ZIP)) as z:
        bank = cc.bank()
        check = cc.Packets(z)
        for i, (g, other, idx, request) in enumerate(p.schedule(True)):
            replies = list(islice(cursor, len(p.MODES)))
            assert [v["method"] for v in replies] == [
                p.MODES[(i + k) % len(p.MODES)] for k in range(len(p.MODES))
            ]
            sample = replies[0]
            names = {
                c.digest(v) for v in (request[3], *request[4]) if isinstance(v, bytes)
            }
            assert set(sample["traces"]) == names
            for address in sample["traces"].values():
                inspect(check(address), graph["literal"], proof)
                proof["pictures"] += 1
            for rec in replies:
                assert (rec["group"], rec["displaced"], rec["read"], rec["traces"]) == (
                    g,
                    other,
                    idx,
                    sample["traces"],
                )
                check.run(request, rec, bank)
                sessions[g] += 1
                for j, answer in enumerate(rec["events"]):
                    original = sample["events"][j]
                    if answer["stop"] == original["stop"] == "complete":
                        assert (
                            answer["cuts"] == original["cuts"]
                            and answer["query_cuts"] == original["query_cuts"]
                        )
        assert next(cursor, None) is None
        assert (
            set(z.namelist()) == check.keys
            and len(check.keys) == len(z.infolist()) == raw["blobs"]
        )
        counts = check.n
    assert (
        counts["sessions"] == p.SESSIONS
        and counts["complete"] + counts["unavailable"] == 2 * p.SESSIONS
    )
    assert (
        counts["answered_pixels"] == 2 * counts["complete"]
        and counts["quoted"] + counts["learned"] == counts["complete"]
    )
    assert all(counts[k] == v for k, v in raw["traffic"].items())
    assert sessions == {k: v * 2 * len(p.MODES) for k, v in p.GROUPS.items()}
    assert proof["pictures"] == raw["search"]["pictures"]
    for k in p.MODES[1:]:
        assert proof["grid"] == raw["search"][k + "_sites"]
        assert proof[k + "_moves"] == raw["search"].get(k + "_moves", 0)
    s.finish(
        "seal",
        t,
        b,
        read=pin,
        verified=True,
        proof=proof,
        sessions=sessions,
        counts=counts,
        files={},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
