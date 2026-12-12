"""Replay the preceding book detector on each held input, without reading target text."""

import sys
import time
from pathlib import Path
from collections import Counter

from radial.stream_unified import Model, IDENTITY, MOUNT
from research.check_stream_ancient_camera import CARD, BASE
from research.check_stream_folio_gate import (
    FREEZE,
    ROOT,
    TEMP,
    pages,
    code,
    development,
    evaluate,
    checked,
    cpu,
    receipt,
    save_rows,
    load_rows,
    write,
    sha,
)


def assess(row, chart, level):
    requested = row["layout"]["strength"] >= level
    active = requested and not chart
    expected_chart = row["domain"] in ("test", "new")
    positive = row["positive"]
    return dict(
        chart=chart,
        desired_chart=expected_chart,
        changed_chart=chart != expected_chart,
        requested=requested,
        active=active,
        miss=positive and not active,
        accepted=positive and active,
        false=active and not positive,
    )


def report(rows):
    counts = Counter()
    for row in rows:
        counts.update(row["decision"])
    return dict(
        counts=counts,
        eligible=bool(counts["accepted"] >= 72 and not counts["false"] and not counts["changed_chart"]),
        unexpected=[
            dict(sha=r["sha"], domain=r["domain"], group=r["group"], ordinal=r["ordinal"])
            for r in rows
            if r["decision"]["false"] or r["decision"]["changed_chart"]
        ],
    )


def run(pin):
    t = time.perf_counter()
    cg = cpu()
    out = ROOT / "priority.json"
    if out.exists():
        raise FileExistsError(out)
    original = checked(FREEZE, pin)
    if original["code"] != code() or sha(MOUNT) != IDENTITY:
        raise ValueError("changed route implementation or settings")
    selected = development(original["selection"])["choice"]
    level = selected["selected"]["level"]
    assert level is not None and selected["admitted"]
    old = list(load_rows(TEMP / "observed.jsonl.gz", original["rows"]))
    assert len(old) == 693 and evaluate(old, level) == original["test"]
    model, _ = Model.load(CARD, expected=BASE, with_shelf=False, books=True)
    rows = []
    try:
        for obs, (meta, image) in zip(old, pages("test"), strict=True):
            if any(obs[k] != v for k, v in meta.items()):
                raise ValueError("order and content differ from original observation")
            page = model.books(image)
            if page is not None:
                page.verify()
            rows.append(dict(**meta, decision=assess(obs, page is not None, level)))
    finally:
        model.close()
    summary = report(rows)
    write(
        out,
        dict(
            source=pin,
            gate=original["selection"],
            desk=BASE,
            plate=IDENTITY,
            implementation={
                k: sha(k)
                for k in (
                    "radial/stream_book_camera.py",
                    "radial/stream_unified.py",
                    Path(__file__).relative_to(Path.cwd()).as_posix(),
                )
            },
            result=summary,
            rows=save_rows(TEMP / "priority.jsonl.gz", rows),
            resources=receipt(cg, t),
        ),
    )
    print(sha(out), summary, receipt(cg, t))


if __name__ == "__main__":
    run(sys.argv[1])
