"""Select reference or source through balanced addresses, preserving every full-size reply."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

from research import allocate_missing_strokes as sample
from research import emit_missing_strokes as trial
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

PIN = "99dc20ab5ee3cedd60eb0f2bdf3c3ed9b998cfaa70d99670dbbd065d4fd8ae7d"
BOUND = "e08a218f58a30f6b5a45522714869f003c9a61faf2eeaa1e4246a973aa24efca"
FILES = trial.LOCAL / "answers"
FREEZE = trial.ROOT / "freeze.json"


def bindings():
    return {
        str(p): sha(p)
        for p in (
            Path(__file__),
            Path(sample.__file__),
            Path(trial.__file__),
            Path(trial.model.__file__),
            trial.ROOT / "bound.json",
            sample.DRAW,
        )
    }


def settings(points, hold):
    yield "forced", "forced", None
    for style in trial.model.MODES:
        for pct, rank in sample.LIMITS:
            score = trial.model.threshold(
                ((points[v][i] for v in trial.VIEWS) for i in hold), style, rank
            )
            yield style + "-" + str(pct), style, score


def preserve(path, album, queries, points, method, cutoff):
    result = trial.model.send(album, queries, points, method, cutoff)
    raw = path.with_suffix(".bin")
    archive = path.with_suffix(".zip")
    with raw.open("xb") as f:
        f.write(result.wire.packet)
    assert sha(raw) == result.wire.canonical
    frame = trial.source.pack(result.answer, archive)
    parsed = trial.source.unpack(archive, frame)
    assert parsed == result.answer
    return dict(
        query=result.wire.query,
        bank=result.wire.bank,
        packet=sha(raw),
        packet_bytes=raw.stat().st_size,
        single_view_frames=frame,
    )


def main(optical_pin):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or sha(trial.ROOT / "bound.json") != BOUND or FILES.exists() or FREEZE.exists():
        raise ValueError("Check bindings and preserve the first release")
    bank, queries, proposals = trial.paired(optical_pin)
    hold = sorted(j + len(bank) for j in sample.restore(PIN))
    assert len(bank) == sample.PRESENT and trial.N == len(bank) + sample.TOTAL
    assert min(hold) >= sample.PRESENT and max(hold) < trial.N
    FILES.mkdir(parents=True)
    methods = {}
    for arm in trial.EYES:
        pts = proposals[arm]
        outcomes = {}
        for key, rule, cutoff in settings(pts, hold):
            records = {}
            for v in trial.VIEWS:
                path = FILES / f"{arm}-{key}-{v}"
                records[v] = preserve(path, bank, queries[v], pts[v], rule, cutoff)
            outcomes[key] = dict(rule=rule, threshold=cutoff, planes=records)
            print(arm, key, flush=True)
        methods[arm] = outcomes
    r = dict(
        optics=optical_pin,
        design=trial.PLAN,
        bindings=bindings(),
        draw=PIN,
        bound=BOUND,
        methods=methods,
        rows=trial.N,
        outputs=2 * trial.N * len(methods) * 7,
        cost=receipt(cg, start),
    )
    assert r["cost"]["swap_bytes"] == 0 and r["cost"]["seconds"] < 2400
    write(FREEZE, r)
    print(sha(FREEZE), r["outputs"])


if __name__ == "__main__":
    main(*sys.argv[1:])
