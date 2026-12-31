"""Paired cold-page comparison. Restore once, open each new reading independently."""

import sys
from time import perf_counter
from zipfile import ZipFile
from itertools import islice
import torch

from . import serve, study as s


def trial(model, page, inquiries, mode):
    begin = perf_counter()
    session = (
        serve.start_page(model, page) if mode == "open" else serve.nullcontext(None)
    )
    replies = []
    with session as seq:
        opened = perf_counter() - begin
        for row, request in inquiries:
            t = perf_counter()
            if isinstance(seq, dict) and request is not None:
                value = seq
            else:
                value, _ = serve.invoke(model, page, request, seq)
            elapsed = perf_counter() - t
            replies.append((row["i"], elapsed, value))
        size = seq.extra_bytes if isinstance(seq, serve.Numbers) else 0
    return dict(
        total=perf_counter() - begin,
        opened=opened,
        extra=size,
        requests=replies,
        mode=mode,
    )


def checked(row, ledger):
    record = dict(row)
    scope = record.pop("requests")
    ids, cost, delta = [], [], []
    for idx, elapsed, value in scope:
        ids.append(idx)
        cost.append(elapsed)
        delta.append(serve.identical(value, ledger[idx]))
    return dict(**record, indices=ids, per_request=cost, mass_gap=max(delta))


def total(measurements):
    paired = []
    for j in range(2):
        passes = [m for m in measurements if m["pass_no"] == j]
        assert len(passes) == 16
        stats = {
            mode: sum(x["total"] for x in passes if x["mode"] == mode)
            for mode in ("open", "fresh")
        }
        paired.append(dict(**stats, speed=stats["fresh"] / stats["open"]))
    return paired


@torch.inference_mode()
def main(pin, read):
    t, b = s.start("times", s.R / "clock.py", s.path("pictured"), *serve.dependencies())
    panel = s.signed("panel", pin)
    photo = s.signed("pictured", read)
    assert photo["panel"] == pin
    engine = serve.load()
    result = []
    with ZipFile(s.file(panel, "inputs.zip")) as bank:
        selected = list(
            islice(
                (g for g in serve.groups(panel, "pictured", bank) if len(g[2]) >= 3), 8
            )
        )
    assert len(selected) == 8
    wanted = {x["i"] for _, _, items in selected for x, _ in items[:3]}
    ledger = {
        x["i"]: x["result"] for x in s.rows(photo, "pictured.gz") if x["i"] in wanted
    }
    assert len(ledger) == 24
    eligible = not any(v["failure"] for v in ledger.values())
    for j in range(2):
        for i, (idx, page, group) in enumerate(selected):
            order = ("open", "fresh") if (j + i) % 2 == 0 else ("fresh", "open")
            for mode in order:
                row = trial(engine, page, group[:3], mode)
                result.append(dict(article=idx, pass_no=j, **checked(row, ledger)))
    paired = total(result)
    s.finish(
        "times",
        t,
        b,
        panel=pin,
        pictures=read,
        comparisons=96,
        complete=eligible,
        paired=paired,
        measurements=result,
        faster=all(h["speed"] > 1 for h in paired),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
