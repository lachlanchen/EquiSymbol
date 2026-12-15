"""Check every shifted drawing and its original two-site alignment from the physical training tapes."""

from pathlib import Path
from collections import Counter
from time import perf_counter
import sys
import numpy as np
from research import compile_ilm_contest as plan
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write

PUBLIC = Path("evidence/stream-v1/jepa/interactions")
PRIVATE = Path(".local/stream-v1/jepa/interactions")
PLAN = PUBLIC / "protocol.md"
REPORT = PUBLIC / "alignment.json"
SCHEDULE = "8ae2db8e0383ca20878e7925657cae0f3bbf89419a17bc07d04408f6aae1f8dc"
TWO = "19ab8038dbc3edd660d44cb2b2875e73eb2eb930def3c1f277c00d28adb702b0"


def tape(folder):
    return (
        np.load(folder / "menu.npy", allow_pickle=False)[:, 0],
        np.memmap(folder / "cells", dtype="<i4", mode="r").reshape(-1, 2),
    )


def unfold(records, raw, *, repeats):
    out = []
    assert len(records) == 4
    for i in range(4):
        q, t, start, code, view = map(int, records[i])
        assert view == i // 2 and 0 < q < q + t <= 960
        a, b = divmod(code, 96)
        assert 0 <= a - q < a - q + b + 1 <= t
        v = raw[start : start + t + q, view].tolist()
        out.append((v[:q], v[q:], a - q, b + 1))
    assert all(x[1] == y[1] for x, y in zip(out[::2], out[1::2], strict=True))
    for x, y in zip(out[:2], out[2:], strict=True):
        assert x[0] == y[0] and x[2:] == y[2:] and (x[1] == y[1]) == repeats
    return out


def check(clean, shown, counts):
    assert all(x[0] == y[0] for x, y in zip(clean, shown, strict=True))
    assert all(w == 1 for q, p, left, w in shown)
    p = clean[0][1]
    order = sorted(range(2), key=lambda j: clean[j][2])
    fresh = [r[1][r[2]] for r in shown[:2]]
    assert len(set(fresh)) == 2 and not set(fresh).intersection(p + shown[0][0] + shown[1][0])
    sites = [set(range(i, i + n)) for q, v, i, n in clean[:2]]
    assert sites[0].isdisjoint(sites[1])
    counts["pairs"] += 1
    counts["original_cells"] += sum(map(len, sites))
    counts["unequal_prefixes"] += int(len(clean[0][0]) != len(clean[1][0]))
    for site in sites:
        moved = {(j + len(p) // 2) % len(p) for j in site}
        assert len(moved) == len(site)
        counts["overlaps_self"] += int(not moved.isdisjoint(site))
        counts["overlaps_either"] += int(not moved.isdisjoint(sites[0] | sites[1]))
        counts["wrapped"] += int(max(moved) + 1 - min(moved) > len(site))
    for variant in range(2):
        built = []
        last = 0
        for j in order:
            _, _, i, n = clean[j]
            built.extend(p[last:i])
            assert shown[2 * variant + j][2] == len(built)
            built.append(fresh[j ^ variant])
            last = i + n
        assert built + p[last:] == shown[2 * variant][1]


def verify(pin):
    if not __debug__ or sha(REPORT) != pin:
        raise ValueError("Supply physical alignment digest")
    result = read(REPORT)
    assert (
        result["schedule"] == SCHEDULE
        and result["plan"] == sha(PLAN)
        and result["code"] == sha(Path(__file__))
    )
    assert result["two"] == TWO == sha(plan.PUBLIC / "two.json")
    plan.verify(SCHEDULE)
    return result


def main(pin):
    start = perf_counter()
    c = cpu()
    if not __debug__ or REPORT.exists() or sha(PLAN) != pin:
        raise ValueError("Original registration required")
    spec = plan.verify(SCHEDULE)
    assert sha(plan.PUBLIC / "two.json") == TWO
    original, raw = tape(plan.core.STORE)
    compact, modified = tape(plan.STORE)
    assert original.shape == compact.shape == (8192, 4, 4, 5)
    counters = {k: Counter() for k in ("en", "zh")}
    for i in range(8192):
        for b in range(4):
            plain = unfold(original[i, b], raw, repeats=True)
            actual = unfold(compact[i, b], modified, repeats=b % 2 == 0)
            if b % 2:
                check(plain, actual, counters["zh" if b >= 2 else "en"])
            else:
                assert plain == actual
    assert sum(c["pairs"] for c in counters.values()) == 16384
    write(
        REPORT,
        dict(
            code=sha(Path(__file__)),
            plan=pin,
            schedule=SCHEDULE,
            teacher=spec["original"],
            two=TWO,
            pairs=counters,
            ordinary=16384,
            cost=receipt(c, start),
        ),
    )
    print(sha(REPORT), counters)


if __name__ == "__main__":
    main(*sys.argv[1:])
