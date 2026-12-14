"""Produce and verify four sets of image choices before any identity join."""

from __future__ import annotations

import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from radial.stream_typebank import Matcher, Table, embed, compile_bank
from radial.stream_stroke_recurrence import from_bytes, to_bytes
from research import train_stream_stroke_recurrence as fit
from research import reserve_stream_stroke_recurrence as source
from research import train_stream_typebank as large
from research.emit_stream_external_ink import raw
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, write
from research.stream_print_bank import BANK, QUERY, check
from research.emit_stream_inline import cpu, receipt

FREEZE = source.SOURCE / "freeze.json"
PAPER = source.LOCAL / "signed"
OUTPUT = source.SOURCE / "addresses.jsonl.gz"
BINARY = source.LOCAL / "eye.bin"
ARMS = ("raw", "large", "small")
SETS = ("original", "light", "multiple")


def restored(pin):
    small, table = fit.restore(pin)
    full, base = large.restore(source.LARGE)
    body = to_bytes(small)
    compact = from_bytes(body, sha256(body).hexdigest())
    assert to_bytes(compact.net) == body
    return dict(raw=None, large=Matcher(full), small=compact), dict(large=base, small=table), body


def enroll(net, cells):
    return raw(cells) if net is None else net.views(cells)["joint"]


def method():
    files = (
        Path(__file__),
        Path("radial/stream_factor_code.py"),
        Path("radial/stream_folio.py"),
        Path("research/emit_stream_external_ink.py"),
        Path("research/stream_exam_kit.py"),
    )
    return {str(p): sha(p) for p in files}


@torch.inference_mode()
def examine(bank, points, ref, arm, case, rows, folder):
    table = bank if isinstance(bank, Table) else Table(bank)
    count = len(table._keys)
    if len(points) != len(rows) or ref is not None and count != len(ref):
        raise ValueError("different number of cells")
    record = dict(entries=count, n=len(rows), vectors=table.sha)
    events = []
    for direction in ("natural", "moved"):
        active = table if direction == "natural" else Table(table._keys.roll(1, dims=0))
        t = perf_counter()
        decisions = active.predict(points)
        elapsed = perf_counter() - t
        ids = active.recover(decisions)
        physical = tuple((v - int(direction == "moved")) % count for v in ids)
        name = f"{case}-{arm}-{direction}"
        with (folder / (name + ".bin")).open("xb") as f:
            f.write(decisions.packet)
        info = dict(packet=sha(folder / (name + ".bin")), bank=active.sha, seconds=elapsed)
        restored = None
        if ref is not None:
            selected = ref.take(physical)
            dest = folder / (name + ".zip")
            info["frames"] = source.pack(selected, dest)
            restored = source.unpack(dest, info["frames"])
            assert selected == restored
        for i, (k, s, g) in enumerate(zip(ids, decisions.scores, decisions.leads, strict=True)):
            obs = dict(address=k, score=s, margin=g)
            if restored is not None:
                obs["answer"] = restored.cells[i].digest
            rows[i]["arms"].setdefault(arm, {})[direction] = obs
        record[direction] = info
        events.append((physical, decisions.leads))
    changed = Counter()
    for a, b, c, d in zip(events[0][0], events[1][0], events[0][1], events[1][1], strict=True):
        if a != b:
            changed["ties" if min(c, d) == 0 else "unique"] += 1
    record["changed"] = dict(changed)
    return record


def run(pin):
    t0 = perf_counter()
    cg = cpu()
    if not __debug__ or any(p.exists() for p in (FREEZE, PAPER, OUTPUT, BINARY)):
        raise FileExistsError("preserve original observations")
    methods = method()
    nets, tables, body = restored(pin)
    inputs = check(large.PINS, BANK, QUERY)
    bank, views = source.inputs(fit.RESERVED)
    with BINARY.open("xb") as f:
        f.write(body)
    PAPER.mkdir()
    all_rows = []
    results = {}
    for case, q in views.items():
        rows = [dict(panel=case, index=i, query=cell.digest, arms={}) for i, cell in enumerate(q.cells)]
        results[case] = {}
        for arm in ARMS:
            t = perf_counter()
            keys = enroll(nets[arm], bank)
            queries = enroll(nets[arm], q)
            results[case][arm] = examine(keys, queries, bank, arm, case, rows, PAPER)
            results[case][arm]["seconds"] = perf_counter() - t
            print(case, arm, len(rows), round(perf_counter() - t, 2))
        all_rows.extend(rows)
    with np.load(QUERY, allow_pickle=False) as q:
        images = q["images"]
    assert images.shape == (2119, 48, 48)
    rows = [
        dict(panel="multiple", index=i, query=sha256(a.tobytes()).hexdigest(), arms={})
        for i, a in enumerate(images)
    ]
    results["multiple"] = {}
    for arm in ARMS:
        t = perf_counter()
        if arm == "raw":
            with np.load(BANK, allow_pickle=False) as b:
                table = Table(compile_bank(None, b["images"], b["addresses"], inputs["identities"]))
        else:
            table = tables[arm]
        points = embed(None if nets[arm] is None else nets[arm].net, images)
        results["multiple"][arm] = examine(table, points, None, arm, "multiple", rows, PAPER)
        results["multiple"][arm]["seconds"] = perf_counter() - t
        del table
        print("multiple", arm, len(rows), round(perf_counter() - t, 2))
    all_rows.extend(rows)
    assert tuple(results) == SETS and check(large.PINS, BANK, QUERY) == inputs and methods == method()
    ledger = save_rows(OUTPUT, all_rows)
    r = dict(
        fit=pin,
        large=source.LARGE,
        reservation=fit.RESERVED,
        code=methods,
        ledger=ledger,
        count=len(all_rows),
        panels=results,
        package=sha(BINARY),
        package_bytes=len(body),
        cost=receipt(cg, t0),
    )
    assert r["cost"]["seconds"] < 2400 and not r["cost"]["swap_bytes"]
    write(FREEZE, r)
    print(sha(FREEZE), r["count"], r["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
