"""Answer both panels from blank outputs before opening any target surfaces."""

from collections import Counter
from time import perf_counter
import sys
import torch
import numpy as np

from . import course as k, study as o, release as r
from .study import c, s
from equisymbol.reading_on import model as m, canvas as cv

GROUP = 20


def restore(pins):
    assert len(pins) == len(o.FITS)
    receipts = {k: o.read(k, h) for k, h in zip(o.FITS, pins, strict=True)}
    ref = receipts["follow"]
    for name, data in receipts.items():
        for key in (
            "preflight",
            "roster",
            "shared",
            "reader",
            "examples",
            "decisions",
            "steps",
            "passes",
            "seed",
            "random",
        ):
            assert data[key] == ref[key], (name, key)
    pre = o.read("preflight", ref["preflight"])
    roster = o.read("roster", ref["roster"])
    assert pre["roster"] == ref["roster"]
    room = k.classroom(roster, pre)
    writers = {}
    for name, data in receipts.items():
        weight = name + ".safetensors"
        net = room.writer(name, o.file(data, weight), data["files"][weight])
        assert k.weight_hash(net) == data["final"]
        assert k.dimensions(net, room.reader) == data["parameters"]
        writers[name] = net
    lessons = k.Lessons.get(roster)
    probe = lessons.batch(np.arange(4), room.device)
    from .fit import recall

    for name in writers:
        scores = recall(writers[name], room, probe)
        assert [c.digest(v.numpy().tobytes()) for v in scores] == receipts[name][
            "checksum"
        ]
    return room, writers, receipts, roster


def predict(room, writers, batch, elapsed, *, compare=True, kwargs=None):
    pics = [(p, q) for _, p, q in batch]
    doc = [dict(input=key, arms={}) for key, _, _ in batch]
    origins = [r.origin_map(r.address(p, q)) for p, q in pics]
    torch.cuda.synchronize()
    stamp = perf_counter()
    ids, basis, extra = room.extend(pics)
    x, lens, questions = cv.inputs(ids, room.device)
    enc = m.features(room.reader.language, basis, x, lens, questions)
    torch.cuda.synchronize()
    elapsed["read"] += perf_counter() - stamp
    for name in writers:
        stamp = perf_counter()
        paths = writers[name].generate(basis, x, enc, **(kwargs or {}).get(name, {}))
        data = cv.unpack(paths.cpu())
        elapsed[name] += perf_counter() - stamp
        for dst, record, current in zip(doc, data, origins, strict=True):
            raw = b"".join(room.tile(j, extra) for j in record["marks"])
            dst["arms"][name] = r.remap(record, raw, extra, len(room.basis), current)
    if not compare:
        return doc
    stamp = perf_counter()
    for dst, (p, q), (pids, qids) in zip(doc, pics, ids, strict=True):
        if dst["input"]["mode"] == "normal":
            first = r.lead(p)
            dst["arms"]["lead"] = r.simple(first, (0, len(first) // 128), "boundary")
            lo, hi, value = room.reader.language.passage(basis[pids], basis[qids])
            dst["arms"]["quotation"] = r.simple(
                p[128 * lo : 128 * hi], (lo, hi), "interval", score=float(value)
            )
    torch.cuda.synchronize()
    elapsed["comparison"] += perf_counter() - stamp
    return doc


@torch.inference_mode()
def main(*pins):
    t, bound = o.begin(
        "write",
        o.R / "write.py",
        o.R / "fit.py",
        *(o.path(k) for k in ("preflight", *o.FITS)),
        *k.SOURCES,
        *r.INTERNAL,
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    start = s.energy()
    room, writers, receipts, roster = restore(pins)
    sources = list(r.views(roster))
    elapsed = Counter()
    items = []
    for i in range(0, len(sources), GROUP):
        group = sources[i : i + GROUP]
        rows = predict(room, writers, group, elapsed)
        for row, (key, p, q) in zip(rows, group, strict=True):
            assert len(list(r.restore(row, key, p, q, room.table, room.lookup))) == len(
                row["arms"]
            )
        items.extend(rows)
        if i % 200 == 0 or len(items) == len(sources):
            print(
                "requests",
                len(items),
                "of",
                len(sources),
                "s",
                round(sum(elapsed.values()), 2),
                flush=True,
            )
    file = "decisions.gz"
    files = {file: c.rows(o.W / file, items)}
    assert items == list(c.consume(o.W / file, files[file]))
    ref = receipts["follow"]
    o.publish(
        "write",
        t,
        bound,
        files=files,
        roster=ref["roster"],
        fits=dict(zip(o.FITS, pins, strict=True)),
        preflight=ref["preflight"],
        presentations=len(items),
        outputs=sum(len(v["arms"]) for v in items),
        marks=sum(a["length"] for v in items for a in v["arms"].values()),
        stops=Counter(a["stop"] for v in items for a in v["arms"].values()),
        group=GROUP,
        seconds=elapsed,
        board=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
