"""Matched visible cell to visible cell times. Include host search in GPU timing."""

from __future__ import annotations

from base64 import b64encode
from contextlib import nullcontext
import os
import sys
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np
import torch

from radial.stream_scroll_reader import extended_view, global_band, deliver
from radial.stream_scroll import best, check
from radial.stream_horizon import solve
from radial.stream_horizon_reader import draw
from research import grade_stream_horizon as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

run = grade.run
MODES = ("certified", "exhaustive", "more")
CODE = "research/time_stream_horizon.py"


def sample(rows):
    lookup = {
        (r["lang"], r["index"]): r
        for r in rows
        if r["collection"] == "xquad" and r["condition"] == "intact"
    }
    info = run.pages.enrolled(run.XQUAD)
    cases = []
    for lang in run.pages.LANGS:
        base = run.pages.PRIVATE / lang
        files = info["sides"][lang]
        queries = load_rows(base / "questions.gz", files["files"]["questions.gz"])
        seen = set()
        originals = run.pages.reopen(base, files)
        for item, (i, q, p, _) in zip(queries, originals, strict=True):
            address = item["doc"], item["paragraph"]
            assert item["index"] == i
            if address in seen:
                continue
            seen.add(address)
            r = lookup[lang, i]
            assert r["page"] == p.fingerprint and r["question"] == q.fingerprint
            cases.append((q, p, r))
            if len(seen) == 16:
                break
        assert len(seen) == 16
    return cases


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def execute(primary, baseline, q, p, mode):
    device = primary.reader.device
    t = timer(device)
    if mode != "more":
        features = primary.measure(q, p)
        start = timer(device)
        result = solve(features, primary.head, exhaust=mode == "exhaustive")
        end = timer(device)
        reply = draw(p, result)
        stop = timer(device)
        visited = result.evaluated
        charged = result.processed
    else:
        reader = baseline.reader
        if len(q) + len(p) <= 960:
            band = next(baseline._bands(q, p.cells, [(0, len(p))], False, None))
        else:
            band = global_band(reader.layer, extended_view(reader, q, p.cells), len(q))
        start = timer(device)
        valid = check(band, len(p))
        pick = best(band)
        end = timer(device)
        reply = deliver(p.cells, pick)
        stop = timer(device)
        visited = int(valid.sum())
        charged = band.size
    return reply, dict(
        front=start - t,
        search=end - start,
        copy=stop - end,
        ns=stop - t,
        visited=visited,
        charged=charged,
        glyphs=len(reply.visual),
        wire=len(reply.packet),
        rgba=sum(len(g.rgba) for g in reply.visual.cells),
    )


@torch.inference_mode()
def measure(nets, cases):
    rows = []
    seen = {}
    for sweep in range(6):
        turn = sweep % 3
        for mode in MODES[turn:] + MODES[:turn]:
            for i, (q, p, record) in enumerate(cases):
                answer, values = execute(*nets, q, p, mode)
                choice = record["answers"]["more" if mode == "more" else "conditional"]
                packet = b64encode(answer.packet).decode()
                image = answer.visual.fingerprint
                if mode != "more":
                    assert seen.setdefault(i, (packet, image)) == (packet, image)
                rows.append(
                    dict(
                        sweep=sweep,
                        index=i,
                        lang=record["lang"],
                        mode=mode,
                        packet=packet,
                        digest=image,
                        address=packet == choice["packet"],
                        ink=image == choice["picture"],
                        **values,
                    )
                )
    return rows


def report(items):
    summary = {}
    for lang in (*run.pages.LANGS, "both"):
        table = {}
        for mode in MODES:
            part = [x for x in items if x["mode"] == mode and (lang == "both" or x["lang"] == lang)]
            shown = [x for x in part if x["sweep"]]
            n = len(part) // 6
            assert n == (32 if lang == "both" else 16) and len(shown) == n * 5
            times = np.asarray([x["ns"] for x in shown]).reshape(5, n)
            sums = times.sum(1)
            table[mode] = dict(
                requests=n,
                verified=len(part),
                ink=sum(x["ink"] for x in part),
                address=sum(x["address"] for x in part),
                full_sweeps_ns=sums.tolist(),
                median_sweep_ms=float(np.median(sums) * 1e-6),
                mean_ms=float(np.median(sums) * 1e-6 / n),
                median_ms=float(np.median(times) * 1e-6),
                p95_ms=float(np.quantile(times, 0.95) * 1e-6),
                median_ms_per_component={
                    k: float(1e-6 * np.median([x[k] for x in shown]))
                    for k in ("front", "search", "copy")
                },
                per_sweep={
                    k: sum(x[k] for x in part[:n])
                    for k in ("wire", "rgba", "glyphs", "visited", "charged")
                },
            )
        summary[lang] = dict(
            arms=table,
            exhaustive_over_certified=table["exhaustive"]["mean_ms"] / table["certified"]["mean_ms"],
            more_over_certified=table["more"]["mean_ms"] / table["certified"]["mean_ms"],
        )
    return summary


def main(hardware, pin, scored):
    t = perf_counter()
    if hardware not in ("cpu", "cuda") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("One pinned host core required")
    path = run.PUBLIC / (hardware + ".json")
    ledger = run.HERE / (hardware + ".gz")
    if sha(grade.RESULT) != scored or path.exists() or ledger.exists():
        raise ValueError("Need scores and a new measurement")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if hardware == "cpu":
        cg = cpu()
    result = read(grade.RESULT)
    assert result["code"] == sha(grade.SCRIPT) and result["freeze"] == pin
    info, rows = run.sealed(pin)
    cases = sample(rows)
    run.old.first.previous.fit.data.lens.numerical()
    with run.train.job(0.64) if hardware == "cuda" else nullcontext() as owner:
        assert owner is None or owner.gpus == (0,)
        device = owner.device if owner else torch.device("cpu")
        init = run.train.energy(owner.gpus) if owner else None
        now = timer(device)
        nets = run.readers(info["bindings"]["pins"], device)
        restore = timer(device) - now
        inventory = [sum(x.numel() for x in model.reader.layer.parameters()) for model in nets]
        assert inventory == [381666] * 2
        records = measure(nets, cases)
        final = run.train.energy(owner.gpus) if owner else None
        timing = report(records)
        private = save_rows(ledger, records)
        assert list(load_rows(ledger, private)) == records
        cost = run.train.guard(t) if owner else receipt(cg, t)
        assert perf_counter() - t < 3600 or (not owner and perf_counter() - t < 7200)
        write(
            path,
            dict(
                score=scored,
                freeze=pin,
                code=sha(CODE),
                hardware=hardware,
                host=next(iter(os.sched_getaffinity(0))),
                parameters=inventory,
                restore_ns=restore,
                timing=timing,
                private=private,
                energy_mJ=[init, final],
                cost=cost,
            ),
        )
        print(sha(path), timing["both"]["exhaustive_over_certified"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
