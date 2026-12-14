"""Measure whole visual requests. No input or decision from the panel is served from a cache."""

from __future__ import annotations
from base64 import b64encode
from contextlib import nullcontext
import os
from pathlib import Path
from time import perf_counter, perf_counter_ns
import sys

import cv2
import numpy as np
import torch

from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import unpack
from radial.glyph_input import GlyphInput
from radial.stream_scroll import Address, windows, RADIX
from research import grade_stream_scroll as grade
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

run = grade.run
SCRIPT = "research/time_stream_scroll.py"
CODE = [SCRIPT, "radial/glyph_input.py", "radial/stream_exchange.py", "radial/stream_ink_sheet.py"]


def sample(records, rows, info):
    docs = {k: set() for k in run.data.LANGS}
    chosen = {}
    for r in records:
        lang = r["lang"]
        if r["view"] != "article" or len(docs[lang]) >= 16 or not r["long"] or r["doc"] in docs[lang]:
            continue
        docs[lang].add(r["doc"])
        chosen[lang, r["index"]] = r["doc"]
    out = []
    for (pre, q, p), r in zip(run.sources(info), rows, strict=True):
        assert all(r[k] == v for k, v in pre.items())
        if r["condition"] == "intact" and r["view"] == "article" and (r["lang"], r["index"]) in chosen:
            out.append((q, p, r))
    assert all(len(u) == 16 for u in docs.values()) and len(out) == 32
    return out


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def measure(reader, examples):
    arms = run.geom.ARMS
    rec = []
    for i in range(4):
        for arm in arms[i:] + arms[:i]:
            for j, (q, cells, info) in enumerate(examples):
                time = clock(reader.reader.device)
                a = reader.select(q, cells, mode=arm)
                ns = clock(reader.reader.device) - time
                expected = info["arms"][arm]
                key, errors = Address.receive(a.packet)
                assert not any(errors) and key.cells(cells) == a.visual
                pic = a.visual.fingerprint
                wire = b64encode(a.packet).decode()
                calls = windows(len(q), len(cells))
                if arm == "prefix":
                    calls = calls[:1]
                if arm == "global":
                    calls = [(0, len(cells))]
                rec.append(
                    dict(
                        iteration=i,
                        arm=arm,
                        lang=info["lang"],
                        index=j,
                        identity=info["index"],
                        ns=ns,
                        source=len(q) + len(cells),
                        working=sum(len(q) + b - u for u, b in calls),
                        packet=wire,
                        digest=pic,
                        address=expected["packet"] == wire,
                        ink=expected["picture"] == pic,
                    )
                )
    return rec


def summarize(rec, n):
    result = {}
    for lang in [*run.data.LANGS, "both"]:
        sub = {}
        for arm in run.geom.ARMS:
            cases = [r for r in rec if (lang == "both" or r["lang"] == lang) and r["arm"] == arm]
            measured = [r for r in cases if r["iteration"] > 0]
            ns = np.array([r["ns"] for r in measured]).reshape(3, -1)
            assert ns.shape[1] == (n if lang == "both" else n // 2)
            for i in range(4):
                assert [r["index"] for r in cases if r["iteration"] == i] == [
                    r["index"] for r in cases if r["iteration"] == 0
                ]
            totals = ns.sum(1)
            sub[arm] = dict(
                sweeps=totals.tolist(),
                median_sweep_ns=float(np.median(totals)),
                mean_ms=float(np.median(totals)) / ns.shape[1] / 1e6,
                median_ms=float(np.median(ns)) / 1e6,
                p95_ms=float(np.quantile(ns, 0.95)) / 1e6,
                all_calls=len(cases),
                address=sum(r["address"] for r in cases),
                ink=sum(r["ink"] for r in cases),
                glyphs=sum(r["source"] for r in cases if r["iteration"] == 0),
                charged=sum(r["working"] for r in cases if r["iteration"] == 0),
            )
        for k, v in sub.items():
            v["times_global"] = sub["global"]["median_sweep_ns"] / v["median_sweep_ns"]
        result[lang] = sub
    return result


def transport(example):
    """Synthetic location check beyond the first screen on an actual recipient page.

    This test deliberately sets the address. Never substitute its answer for an
    independently selected one. No hidden case, prediction or text is published.
    """
    _, cells, _ = example
    rng = np.random.default_rng(834822)
    a = rng.integers(256, size=(21, 37, 4), dtype=np.uint8)
    a[:, :, 3] = 255
    mark = Glyph(37, 21, a.tobytes())
    assert mark not in cells and len(cells) > 1025
    where = len(cells) - 1
    origin = cells[:where] + (mark,)
    key = Address(where, 1)
    clean = key.pack()
    bits = np.unpackbits(np.frombuffer(clean, np.uint8))
    k = 0
    for width in RADIX:
        bits[k + rng.choice(2 * width, width // 2 - 1, replace=False)] ^= 1
        k += 2 * width
    address, errors = Address.receive(np.packbits(bits).tobytes())
    assert address == key and errors == (31, 31, 31, 63)
    block = address.cells(origin)
    assert len(block) == 1 and block.cells[0].rgba == a.tobytes()
    layer = GlyphInput()
    rendered = layer.export(layer.inspect(block), packet=True)
    assert (
        unpack(rendered["input.html"])
        == Folio.read(rendered["input-000.png"])
        == layer.unpack(rendered["input.eqg"])
        == block
    )
    return dict(
        test="specified-address-only",
        glyph_known=False,
        after_1024=where >= 1024,
        bytes=len(clean),
        errors=errors,
        same_full_colour=True,
        html=True,
        frame=True,
        packet=True,
    )


@torch.inference_mode()
def main(hardware, freeze, score):
    if hardware not in ("cpu", "cuda") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Require one host core")
    target = run.PUBLIC / (hardware + ".json")
    ledger = run.HERE / (hardware + ".gz")
    start = perf_counter()
    if not score or sha(grade.RESULT) != score or target.exists() or ledger.exists():
        raise ValueError("Expected unique scored run")
    outcome = read(grade.RESULT)
    assert outcome["release"] == freeze and outcome["code"] == sha(grade.SCRIPT)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if hardware == "cpu":
        cg = cpu()
    info, rows = run.frozen(freeze)
    records = load_rows(grade.DETAIL, outcome["ledger"])
    cases = sample(records, rows, read(run.data.RESULT))
    run.first.previous.fit.data.lens.numerical()
    with run.train.job(0.64) if hardware == "cuda" else nullcontext() as owner:
        assert owner is None or owner.gpus == (0,)
        device = owner.device if owner else torch.device("cpu")
        initial = run.train.energy(owner.gpus) if owner else None
        now = clock(device)
        reader = run.Scroll.load(info["bindings"]["fit"], device=device)
        restore = clock(device) - now
        model = reader.reader.layer
        trainable = sum(p.numel() for p in model.parameters())
        assert trainable == 381666
        file = Path(read(run.train.paths("find", "shift")[0])["file"])
        assert sha(file) == info["bindings"]["state"]
        records = measure(reader, cases)
        final = run.train.energy(owner.gpus) if owner else None
        timing = summarize(records, len(cases))
        private = save_rows(ledger, records)
        assert list(load_rows(ledger, private)) == records
        check = transport(cases[0])
        cost = run.train.guard(start) if owner else receipt(cg, start)
        if owner:
            assert cost["cgroup_peak"] <= 14 * 2**30 and cost["allocated"] < 18 * 2**30
        assert perf_counter() - start < 7200
        report = dict(
            score=score,
            freeze=freeze,
            code={k: sha(k) for k in CODE},
            hardware=hardware,
            core=next(iter(os.sched_getaffinity(0))),
            parameters=trainable,
            parameter_bytes=sum(x.nbytes for x in model.parameters()),
            weight_file=file.stat().st_size,
            energy_mJ=[initial, final],
            restore_ns=restore,
            cases=len(cases),
            calls=len(records),
            cost=cost,
            private=private,
            timing=timing,
            wire=check,
        )
        write(target, report)
        print(sha(target), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
