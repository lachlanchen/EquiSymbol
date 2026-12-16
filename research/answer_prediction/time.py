"""Matched single-question timing from observed RGBA glyphs to returned ones."""

from __future__ import annotations
from collections import defaultdict
from contextlib import nullcontext
import sys
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from radial import stream_parallel_reader
from radial.stream_edges import Edges
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import emit, grade, train


ARMS = (*train.MODES, "more", "pages")
PUBLIC = train.PUBLIC / "time"
LIMIT = 16


def roster(h):
    """Fixed prefix within panel prior to checking any response."""
    assert sha(grade.LEDGER) == h
    first = defaultdict(list)
    for r, (s, q, p) in zip(load_rows(grade.LEDGER, h), emit.prior.requests(), strict=True):
        assert all(s[k] == r[k] for k in s)
        key = "/".join((s["section"], s["view"], r["language"]))
        if key in grade.MAIN and len(first[key]) < LIMIT:
            first[key].append((r, q, p))
        if sum(map(len, first.values())) == 3 * LIMIT:
            break
    assert [len(first[k]) for k in grade.MAIN] == [LIMIT] * 3
    return [(k, r, q, p) for k in grade.MAIN for r, q, p in first[k]]


def load(dev, bindings):
    models = {}
    costs = {}
    previous = read(emit.prior.FREEZE)["bindings"]
    for key in ARMS:
        sync(dev)
        begin = perf_counter()
        if key == "pages":
            model = emit.prior.base.whole.load(emit.prior.base.PAGES, device=dev)
            assert model.joint is None
        elif key == "more":
            model = stream_parallel_reader.load(key, previous["terminals"][key], device=dev)
        else:
            model = train.restore(key, bindings["terminals"][key], bindings["trial"], dev)
        sync(dev)
        elapsed = perf_counter() - begin
        base = sum(p.numel() for p in model.layer.parameters())
        camera = sum(p.numel() for p in model.eye.parameters()) if key == "pages" else 0
        costs[key] = dict(load_seconds=elapsed, body=base, camera_extra=camera, parameters=base + camera)
        models[key] = model
    assert costs["pages"]["parameters"] == grade.BASE and costs["more"]["parameters"] == 381666
    return models, costs


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def single(reader, case, device, name, sweep):
    tag, r, q, p = case
    sync(device)
    start = perf_counter_ns()
    pairs = [(q, p)]
    ans = reader.choose(pairs, reader.observe(pairs))[0]
    pixels = ans.visual
    sync(device)
    elapsed = perf_counter_ns() - start
    loc, changes = Edges.receive(ans.edges)
    assert not any(changes) and loc.left == ans.left and loc.subset(p) == pixels == pixels.strip_labels()
    expected = r["arms"][name]
    match = ans.left == expected["left"] and pixels.fingerprint == expected["pixels"]
    return dict(
        panel=tag,
        uid=r["uid"],
        q_pixels=r["q_pixels"],
        p_pixels=r["p_pixels"],
        sizes=r["sizes"],
        pass_index=sweep,
        model=name,
        ns=elapsed,
        start=ans.left,
        right=ans.left + len(pixels),
        pixels=pixels.fingerprint,
        parity=match,
    )


def summary(records):
    result = {}
    for name in ARMS:
        rows = [r for r in records if r["model"] == name]
        elapsed = np.array([r["ns"] for r in rows], dtype=np.int64)
        assert len(rows) == 3 * LIMIT * 3 and elapsed.min() > 0
        total = [sum(r["ns"] for r in rows if r["pass_index"] == i) * 1e-9 for i in range(3)]
        result[name] = dict(
            calls=len(rows),
            seconds=total,
            total=sum(total),
            median_ms=float(np.median(elapsed) / 1e6),
            p95_ms=float(np.percentile(elapsed, 95) / 1e6),
            same=sum(r["parity"] for r in rows),
        )
    for k, info in result.items():
        info["speed_vs_pages"] = result["pages"]["total"] / info["total"]
    return result


@torch.inference_mode()
def main(hardware, pin):
    t = perf_counter()
    if hardware not in ("cuda", "cpu") or not __debug__ or sha(grade.RESULT) != pin:
        raise ValueError("Require scored predictions")
    out = PUBLIC / (hardware + ".json")
    ledger = PUBLIC / (hardware + ".jsonl.gz")
    if out.exists() or ledger.exists():
        raise FileExistsError(out)
    gradebook = read(grade.RESULT)
    assert gradebook["answers"] == sha(emit.FREEZE) and sha(emit.prior.FREEZE) == emit.PREVIOUS
    bindings = read(emit.FREEZE)["bindings"]
    assert bindings == emit.bindings(bindings["trial"], bindings["terminals"].values())
    use_gpu = hardware == "cuda"
    c = train.bounds(20, True) if use_gpu else cpu()
    emit.prior.base.previous.fit.data.lens.numerical()
    with train.job(0.64) if use_gpu else nullcontext() as run:
        dev = run.device if use_gpu else torch.device("cpu")
        cases = roster(gradebook["ledger"])
        nets, loads = load(dev, bindings)
        for key in ARMS:
            for case in cases[::LIMIT]:
                single(nets[key], case, dev, key, -1)
        rows = []
        before = train.energy(run.gpus) if use_gpu else None
        for i in range(3):
            for j, case in enumerate(cases):
                order = list(ARMS if (j + i) % 2 == 0 else ARMS[::-1])
                offset = (j + 2 * i) % len(order)
                for key in order[offset:] + order[:offset]:
                    rows.append(single(nets[key], case, dev, key, i))
        after = train.energy(run.gpus) if use_gpu else None
        reports = summary(rows)
        valid = all(x["same"] == x["calls"] for x in reports.values())
        decision = {
            k: valid
            and reports[k]["speed_vs_pages"] >= 100
            and gradebook["decision"]["quality_at_100x"][k]["comparable"]
            for k in ("predict", "direct")
        }
        h = save_rows(ledger, rows)
        assert summary(list(load_rows(ledger, h))) == reports
        write(
            out,
            dict(
                scores=pin,
                hardware=hardware,
                ledger=h,
                loads=loads,
                times=reports,
                all_outputs_verified=valid,
                quality_at_100x_wall=decision,
                board=[before, after],
                source=sha("research/answer_prediction/time.py"),
                cost=train.guard(t) if use_gpu else receipt(c, t),
            ),
        )
        print(sha(out), len(rows), valid, decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
