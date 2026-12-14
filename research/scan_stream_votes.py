"""Exact packed pretraining overlap for the two appearances of each paragraph."""

from __future__ import annotations
from time import perf_counter
import sys
import numpy as np

from research import reserve_stream_votes as pool
from research import screen_stream_shaped as scan
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

REPORT = pool.PUBLIC / "language.json"
RECORDS = pool.HERE / "language.json"
CODE = [*scan.BOUND, "research/reserve_stream_shaped.py", "research/scan_stream_votes.py"]


def candidates(pin):
    sources = pool.signed(pin)["parts"]["baidu"]
    docs = pool.raw("baidu")
    stream = load_rows(pool.LOCAL / "baidu/questions.gz", sources["files"]["questions.gz"])
    rows = []
    for j, t in enumerate(stream):
        assert t["index"] == j and t["source"] == [0, t["ordinal"], 0]
        rows.append(pool.address(docs, t["source"]))
    assert len(rows) == sources["scope"]["candidates"]["selected"]
    assert len(set(rows)) == len(rows)
    return rows


def doubled(pairs):
    table = pool.src.twin.turn()
    alternate = [(q.translate(table), p.translate(table)) for q, p in pairs]
    assert all(
        a.translate(table) == q and b.translate(table) == p
        for (a, b), (q, p) in zip(alternate, pairs, strict=True)
    )
    return pairs + alternate


def main(pin):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or REPORT.exists() or RECORDS.exists():
        raise ValueError("Preserve original membership check")
    pairs = candidates(pin)
    texts = [p for _, p in doubled(pairs)]
    n = len(pairs)
    short = np.array([len(scan.panel.retained(p)) < scan.WIDTH for p in texts])
    meta = scan.pages.authenticated(scan.ARCHIVE)
    assert meta["bindings"][str(scan.pages.DROPPED)] == sha(scan.pages.DROPPED)
    dropped = read(scan.pages.DROPPED)
    codec, _ = scan.pages.lexicon()
    pools = scan.pages.reader(codec, "fit")
    texts += scan.probes(codec, pools, dropped)
    screen = scan.Screen(texts)
    print("candidate windows", len(screen.address), flush=True)
    used = np.zeros(len(texts), bool)
    notes = {}
    spots = {}
    for k, group in enumerate(scan.pages.GROUPS):
        t = perf_counter()
        stats, hits = screen.run(pools, k, dropped[group])
        ref = meta["fit"]["groups"][group]
        assert all(stats[key] == ref[key] for key in ("records", "glyphs"))
        assert hits[2 * n + k, 0] > 0
        spots[group] = screen.confirm(codec, pools.inputs[k], hits, texts)
        assert len(spots[group]) == int((hits[:, 0] > 0).sum())
        used |= hits[:, 0] > 0
        notes[group] = dict(
            **stats,
            control=True,
            original=int((hits[:n, 0] > 0).sum()),
            alternate=int((hits[n : 2 * n, 0] > 0).sum()),
            seconds=perf_counter() - t,
        )
        print(
            group,
            notes[group]["original"],
            notes[group]["alternate"],
            round(notes[group]["seconds"], 2),
            flush=True,
        )
    assert used[2 * n :].all()
    total = {k: sum(row[k] for row in notes.values()) for k in scan.FIELDS}
    assert total["records"] == 9258002 and total["glyphs"] == 14692328578
    flags = used[: 2 * n] | short
    write(RECORDS, dict(spots=spots, used=used[: 2 * n].tolist(), short=short.tolist()))
    stats = dict(
        n=n,
        original=int(used[:n].sum()),
        alternate=int(used[n : 2 * n].sum()),
        either=int((used[:n] | used[n : 2 * n]).sum()),
        short=int((short[:n] | short[n:]).sum()),
        clear=int((~(flags[:n] | flags[n:])).sum()),
    )
    write(
        REPORT,
        dict(
            enrollment=pin,
            corpus=scan.ARCHIVE,
            code={k: sha(k) for k in CODE},
            binary=screen.code,
            width=scan.WIDTH,
            totals=total,
            notes=notes,
            candidates=stats,
            local=sha(RECORDS),
            cost=receipt(cg, start),
        ),
    )
    print(stats, sha(REPORT))


def opened(pin, source):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Require pretraining overlap results")
    status = read(REPORT)
    assert status["enrollment"] == source and status["local"] == sha(RECORDS)
    assert status["code"] == {k: sha(k) for k in CODE}
    return read(RECORDS)


if __name__ == "__main__":
    main(*sys.argv[1:])
