"""Score all pages for each single question, including the uncompressed control."""

import os
import sys
from time import perf_counter
from collections import Counter
import torch
from safetensors.torch import load, save

from equisymbol.visual_dialogue import page_search as p, page_centering as m
from research.page_search import features, rank as previous, seal
from research.reading_field import study as gpu
from research.visual_dialogue import common as c, learn
from . import study as s


def tick():
    torch.cuda.synchronize()
    return perf_counter()


def as_dict(rank):
    return dict(scores=list(rank.scores), path=list(rank.path), winner=rank.winner)


def read_family(lib, items, bank, full, existing):
    pages = [x["packed"][0] for _, x in items]
    dense = [x["dense"][0] for _, x in items]
    t = tick()
    few = bank.index(pages)
    t1 = tick()
    all_patches = tuple(
        m.offset(a, torch.ones(len(a), device=a.device, dtype=torch.int64), pages)
        for a in full
    )
    t2 = tick()
    assert bank.mass == tuple(len(x) for x in full)
    # Averages of maxima dominate the support at the average in exact arithmetic.
    # Sixteen nonnegative probabilities, a 4-level float32 sum, two roundings
    # to integer scores and the formation of the means allow <=8 lattice units.
    signed = [
        (x - y) / n
        for k, n in enumerate(bank.mass)
        for x, y in zip(all_patches[k], few[k], strict=True)
    ]
    assert min(signed) >= -8
    clocks = Counter(build=t1 - t, full_build=t2 - t1)
    answers = []
    for i, (item, pack) in enumerate(items):
        for slot, q in enumerate(pack["packed"][1:]):
            key = item["pair"], slot
            old = existing[key]
            assert i == old["index"]
            t = tick()
            raw = p.solve(q, pages)
            clocks["raw"] += tick() - t
            t = tick()
            result = bank.select(q, pages, few)
            clocks["calibrated"] += tick() - t
            assert as_dict(raw) == old["packed"] and result.raw == raw
            t = tick()
            assert as_dict(p.solve(q, dense, packed=False)) == old["dense"]
            clocks["dense"] += tick() - t
            z = result.style
            n = bank.mass[z]
            h = result.quarter
            test = m.scores(raw.scores, all_patches[z], len(q), n, h)
            unit = m.scores(raw.scores, few[z], len(q), n, 4)
            g = m.guard(result.adjusted.scores, test)
            assert not g["certified"] or g["page"] == m.winner(test)
            answers.append(
                dict(
                    pair=key[0],
                    slot=slot,
                    library=lib,
                    index=i,
                    width=len(q),
                    style=z,
                    quarter=h,
                    denom=result.denominator,
                    raw=as_dict(raw),
                    adjusted=as_dict(result.adjusted),
                    unit=list(unit),
                    reference=list(test),
                    proof=g,
                )
            )
    return answers, dict(
        pooled=few, full=all_patches, slack=[min(signed), max(signed)], seconds=clocks
    )


@torch.inference_mode()
def main(pin, earlier):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    t = s.begin("rank", True)
    trial = s.read("fit", pin)
    base = s.base.read("fit", trial["base"])
    meta = s.base.read("features", trial["features"])
    assert earlier == s.PANEL and trial["base"] == s.SOURCE
    control = s.base.read("rank", earlier)
    assert control["fit"] == s.SOURCE
    existing = seal.ranks(control)
    b = (
        trial["bindings"]
        | control["bindings"]
        | s.bind(
            s.path("fit"),
            s.WEIGHTS,
            s.base.path("rank"),
            s.R / "rank.py",
            s.base.R / "seal.py",
            s.LEAN,
            s.A / "proof.json",
            s.A / "theory.md",
        )
    )
    proof = c.read(s.A / "proof.json")["modules"][str(s.LEAN)]
    c.check(s.LEAN, proof["source"])
    assert proof["count"] >= 5
    status = {}
    rows = []
    offsets = {}
    with features.reader(meta, "panel") as (records, read), gpu.device(status) as dev:
        net = p.Alphabet.restore(
            c.check(s.base.WEIGHTS, base["weights"]).read_bytes(), dev
        )
        assert learn.digest(net.state_dict()) == base["terminal"]
        bank = m.Center.restore(c.check(s.WEIGHTS, trial["weights"]).read_bytes(), dev)
        all_patches = load(c.check(s.SAMPLES, trial["samples"]).read_bytes())
        full = tuple(all_patches[unit].to(dev) for unit in s.FAMILIES)
        banks, index, space, project = previous.project(records, read, net)
        assert c.digest(index) == control["index"] and space == control["bytes"]
        observed = {
            str(2 * d["pair"] + j): a["packed"][1 + j].contiguous().cpu()
            for lib in s.FAMILIES
            for d, a in banks[lib]
            for j in range(2)
        }
        assert len(observed) == 640
        for lib in s.FAMILIES:
            got, offsets[lib] = read_family(lib, banks[lib], bank, full, existing)
            rows.extend(got)
            print(lib, len(got), offsets[lib]["seconds"], flush=True)
    assert [(r["pair"], r["slot"]) for r in rows] == list(existing.keys()) and len(
        rows
    ) == 640
    query = c.install(s.QUERIES, lambda f: f.write(save(observed)))
    s.publish(
        "rank",
        t,
        b,
        questions=query,
        fit=pin,
        baseline=earlier,
        ledger=c.rows(s.RANK, rows),
        offsets=offsets,
        cases=len(rows),
        gpu=status,
        projection_s=project,
        totals=bank.mass,
        quarters=bank.quarters,
        bytes=len(index),
        extra=320 * 3 * 8,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
