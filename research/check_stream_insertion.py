"""Read the actual paired optical arrays without using the context corruption sampler."""

from collections import Counter
from time import perf_counter
import sys

import numpy as np
from research import prepare_stream_insertion as b
from research.stream_referents import ANSWERS, RESERVE
from research.stream_referent_books import excluded, entries
from research.stream_legend import read, sha, write

AUDIT = b.PUB / "input-replay.json"


def verify(pin, audit):
    if sha(AUDIT) != audit:
        raise ValueError("Replay required")
    check = read(AUDIT)
    if check["data"] != pin or check["checker"] != sha(__file__) or check["count"] != b.N:
        raise ValueError("Replay stale")
    return b.check_data(pin)


def check_arrays(offsets, left, right, names, eligible, forbidden, protected, apply=True):
    assert len(left) == len(right) and len(offsets)
    assert (offsets[:, 0] == np.cumsum(offsets[:, 1], dtype=np.int64) - offsets[:, 1]).all()
    assert int(offsets[:, 1].sum()) == len(left)
    seen, background, position = Counter(), set(), Counter()
    equal = 0
    contained = 0
    for i, (start, n, p, q) in enumerate(offsets.tolist()):
        assert 0 <= p <= q < n <= 94
        seq = []
        for plane in (left, right):
            parts = [names[k] for k in plane[start : start + n].tolist()]
            assert all(isinstance(c, str) and len(c) == 1 for c in parts)
            s = "".join(parts)
            assert b.h(s) not in forbidden
            seq.append(s)
        u, v = seq
        assert sorted(u) == sorted(v)
        mark = u[p : q + 1]
        assert all(s.find(mark) == p and s.rfind(mark) == p for s in seq)
        assert mark in eligible and mark not in protected
        if apply:
            assert (
                (len(mark) <= 12 and mark.isascii() and mark.isalpha())
                if i % 8 == 7
                else len(mark) == 1 and b.HAN.fullmatch(mark)
            )
        seen[mark] += 1
        equal += int(u == v)
        h = set(u[:p] + u[q + 1 :]) & protected
        contained += bool(h)
        background.update(h)
        position["start" if p == 0 else "end" if q == n - 1 else "middle"] += 1
    return dict(
        subjects=len(seen),
        positions=len(left),
        identical=equal,
        held_in_background=len(background),
        background_includes_panel_character=contained,
    ), position


def main(pin):
    start = perf_counter()
    cg = b.cpu()
    assert not AUDIT.exists()
    d = b.check_data(pin)
    assert sha(ANSWERS) == read(RESERVE)["answers"]
    titles = {r["raw"]["c"] for r in read(ANSWERS)["entries"]}
    banned = excluded()
    allowed, roles = entries(banned)
    pool = {allowed[i][0] for a in ("han", "latin") for i in roles["fit", a]}
    assert not titles & pool
    words = banned[1] | {s["digest"] for s in read(b.REGISTER)["cases"]}
    old = read(b.DATA / "map.json")
    more = read(b.PROJECT)
    assert len(more) == len(set(more)) == d["new_cells"]
    assert not set(more) & {s for s in old if isinstance(s, str)}
    text = old + more
    table = np.load(b.PLANE)
    painter = b.Spellings(b.Tiles.load())
    for c, z in zip(more, table, strict=True):
        g = painter.cell(c)
        # Reconstruct 16 x 16 average ink and all 256 parity signs directly.
        raw = np.asarray(g.visual(32).convert("L"))
        p = (255 - raw).reshape(16, 2, 16, 2).sum((1, 3)).astype(np.float32) / 1020
        v = int(g.digest[:6], 16)
        k = [1 - 2 * ((i & (v >> s)).bit_count() % 2) for s in (18, 12, 6, 0) for i in range(64)]
        assert np.array_equal(z[:256], p.ravel()) and np.array_equal(z[256:], np.array(k) / 8)
    with np.load(b.FIT) as a:
        r = a["row"]
        assert len(r) == b.N and r.shape[1] == 4
        stats, which = check_arrays(r, a["intact"], a["shuffled"], text, pool, words, titles)
    assert all(d["draws"][k] == v for k, v in stats.items())
    write(
        AUDIT,
        dict(
            data=pin,
            checker=sha(__file__),
            new_cells=len(more),
            total=len(text),
            count=len(r),
            statistics=stats,
            locations=which,
            resources=b.receipt(cg, start),
        ),
    )
    print(sha(AUDIT), stats, which)


if __name__ == "__main__":
    main(*sys.argv[1:])
