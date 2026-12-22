"""Revisit original strokes at every competitive location. No answers or labels from the test annotations."""

import sys
from collections import Counter
from hashlib import sha256
from time import perf_counter_ns as now
from zipfile import ZipFile
import struct
import cv2
import numpy as np
import torch
from equisymbol.visual_dialogue import return_original as m, reading
from research.reading_field import study as gpu
from research.conditional_ink import seal as previous
from research.bilingual_evidence import source, frame, write, edition
from . import study as s, fit
from .study import c

PATH = s.W / "issued.jsonl.gz"
ARMS = ("initial", "original", "reduced", "frozen", "exchanged")
CHECKS = 16


def panel(rows):
    result = set()
    for lang in ("en", "zh"):
        seen = set()
        for i, r in enumerate(rows):
            if r["language"] == lang and r["rgb"] not in seen:
                result.add(i)
                seen.add(r["rgb"])
                if len(seen) == CHECKS:
                    break
        assert len(seen) == CHECKS
    return result


def sources(pin):
    rows, doc, b = previous.closed(pin)
    again, writer, more = write.release(doc["writer"])
    assert again == rows and len(rows) == 4525
    packets = write.packets(rows, writer)
    assert len(packets) == len(rows)
    return rows, doc, packets, b | more


def pages(rows, doc):
    with ZipFile(edition.original("test.zip")) as photos:
        for batch, path in frame.groups(previous.emit.PATH, rows, doc, pixels=True):
            with ZipFile(path) as z:
                for r in batch:
                    i = r["ordinal"]
                    frame.aligned(rows[i], r)
                    image = source.photo(photos, rows[i])
                    d = previous.emit.arrays(z, i, r["arrays"])
                    yield i, r, image, d


def name(img, area):
    out = sha256(struct.pack("<II", area[2] - area[0], area[3] - area[1]))
    for top in range(area[1], area[3], 512):
        out.update(
            img.crop((area[0], top, area[2], min(top + 512, area[3])))
            .convert("RGB")
            .tobytes()
        )
    return out.hexdigest()


def address(sheet, boxes, j):
    answer = sheet.take(boxes[j])
    assert answer["box"] == boxes[j].tolist()
    return dict(rgb=name(sheet.photo, answer["box"]), **answer)


def tile(r, packet, foreign=False):
    assert c.digest(packet) == r["foreign" if foreign else "answer"]
    strip = reading.opaque(packet)
    q = m.g.marks(strip)
    actual = previous.emit.m.cue(q, 1)
    assert r["cue"]["foreign_y" if foreign else "answer"] == dict(
        sha=c.digest(actual.tobytes()), present=q is not None
    )
    return q


def one(rows, i, r, image, d, packets, nets, inspect):
    j = rows[i]["donor"]
    assert r["donor"] == j != i and rows[i]["language"] == rows[j]["language"]
    assert rows[i]["rgb"] != rows[j]["rgb"]
    boxes = d["boxes"]
    sheet = previous.emit.Original(image)
    first = previous.emit.scores(d)["combined"]
    base = int(np.argmax(first))
    assert r["arms"]["combined"] == dict(choice=base, **sheet.take(boxes[base]))
    start = now()
    q = tile(r, packets[i])
    foreign = tile(r, packets[j], True)
    grey = m.g.gray(image)
    shared = now() - start
    arms = {}
    for k in ARMS:
        start = now()
        query = foreign if k == "exchanged" else q
        if k == "initial":
            selected = m.locate(first, None)
        else:
            net = nets[1 if k == "frozen" else 0]
            view = m.Page(net, grey, boxes, reduced=k == "reduced")
            selected = view.find(first, query)
        elapsed = now() - start
        assert selected.base == base
        idx = selected.winner
        extra = None
        if k != "initial" and inspect:
            start = now()
            dense = m.Page(net, grey, boxes, reduced=k == "reduced").find(
                first, query, complete=True
            )
            duration = now() - start
            vals = dense.values[: selected.visited]
            extra = dict(
                choice=dense.winner,
                score=dense.score,
                visited=dense.visited,
                padded=dense.padded,
                ns=duration,
                identical=np.array_equal(vals, selected.values),
                max_error=float(np.max(abs(vals - selected.values), initial=0.0)),
                values=dense.values.tolist(),
            )
        arms[k] = dict(
            **selected.compact(),
            **address(sheet, boxes, idx),
            site=int(d["ids"][idx]),
            values=selected.values.tolist(),
            ns=elapsed,
            dense=extra,
        )
    return dict(
        **frame.record(rows[i]),
        donor=j,
        arrays=r["arrays"],
        answer=r["answer"],
        foreign=r["foreign"],
        present=q is not None,
        foreign_present=foreign is not None,
        shared_ns=shared,
        arms=arms,
        check=inspect,
        sites=len(first),
    )


def collect(rows, doc, packets, nets, count):
    tests = panel(rows)
    for i, r, image, d in pages(rows, doc):
        assert i == count["n"]
        row = one(rows, i, r, image, d, packets, nets, i in tests)
        count["n"] += 1
        count["sites"] += row["sites"]
        count["dense"] += int(row["check"])
        count["empty"] += int(not row["present"])
        if (i + 1) % 250 == 0:
            print("photographs", i + 1, count["sites"], flush=True)
        yield row
    assert count["n"] == len(rows) and count["dense"] == 2 * CHECKS


def main(pin, prior):
    t = s.begin("emit")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    info, b = fit.loaded(pin)
    rows, dense, packets, more = sources(prior)
    material, aff = s.read("material", info["material"])
    assert material["projection"] == dense["projection"]
    b |= more | aff | s.bind(s.R / "emit.py")
    count = Counter()
    details = {}
    with gpu.device(details) as device:
        nets = (
            m.load(sha=info["weights"], device=device),
            m.load(
                sha=fit.origin(),
                path=fit.eye.weight("matcher"),
                parent=True,
                device=device,
            ),
        )
        private = c.rows(PATH, collect(rows, dense, packets, nets, count))
    s.publish(
        "emit",
        t,
        b,
        fit=pin,
        field=prior,
        writer=dense["writer"],
        private=private,
        gpu=details,
        counts=count,
        arms=ARMS,
        cap=m.CAP,
        batch=m.BATCH,
        test_references=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
