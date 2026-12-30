"""Compute the same first page and shortlist on CPU and GPU without reading answer labels."""

import copy
from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.optics import press
from . import alignment as a, study as s, papers, infer


@torch.inference_mode()
def compare(doc, records, source, reader, ondevice):
    def rank(scores):
        order = doc.choose(scores, max(1, len(doc.sources)))
        return tuple(v.location for v in order)

    features = doc.features(source)
    data = {}
    for key in s.TREATMENTS:
        raw = records[key]
        assert np.array_equal(raw, a.article.classify(reader[key], *features))
        order = rank(raw)
        if not order:
            continue
        start = perf_counter()
        gpu = a.article.classify(ondevice[key], *features)
        run = perf_counter() - start
        other = rank(gpu)
        data[key] = dict(
            seconds=run,
            first=order[:1] == other[:1],
            ordered=order[:5] == other[:5],
            set=sorted(order[:5]) == sorted(other[:5]),
            entire=order == other,
            gap=float(abs(raw - gpu).max()),
        )
    return data


def check(mode, r, roster, reader, ondevice):
    tally = {k: Counter() for k in s.TREATMENTS}
    start = perf_counter()
    course = s.rows(roster, papers.path("dev"))
    reg = a.article.visual.paint(" ").cells + press().cells
    with ZipFile(s.file(r, r["stage"] + "/archive.zip")) as archive:
        for j, (src, item) in enumerate(
            zip(course, s.rows(r, r["stage"] + "/index.jsonl.gz"), strict=True)
        ):
            doc, queries = a.materials(src, item, mode == "camera", reg, archive)
            for q, meta in zip(queries, item["queries"], strict=True):
                if q is None:
                    continue
                arrays = {
                    k: np.frombuffer(archive.read(addr), "<f4")
                    for k, addr in meta["scores"].items()
                }
                result = compare(doc, arrays, q, reader, ondevice)
                assert bool(result) == bool(meta["rank"]["match"])
                for name, rec in result.items():
                    tally[name]["queries"] += 1
                    tally[name]["seconds"] += rec["seconds"]
                    tally[name]["max_error"] = max(
                        float(tally[name]["max_error"]), rec["gap"]
                    )
                    for term in ("first", "ordered", "set", "entire"):
                        tally[name][term] += int(rec[term])
            if j % 32 == 0:
                print(mode, j, tally["match"]["queries"], flush=True)
    return dict(details=tally, seconds=perf_counter() - start)


def main(pin):
    t, b = s.begin(
        "order",
        s.R / "ordering.py",
        s.R / "alignment.py",
        s.path("check"),
        s.path("seal"),
        s.path("roster"),
        s.R / "infer.py",
        gpu=True,
    )
    assert __debug__
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rec = s.read("check", pin)
    assert rec["verified"]
    document = s.read("seal", rec["seal"])
    assert document["verified"]
    models, h = infer.models(document["models"])
    roster = s.read("roster", h)
    meter = s.energy.energy()
    running = {k: copy.deepcopy(models[k]).cuda() for k in s.TREATMENTS}
    counts = {}
    for label, address in document["runs"].items():
        run = s.read(infer.stem(label), address)
        assert run["roster"] == h and run["models"] == document["models"]
        counts[label] = check(label, run, roster, models, running)
    s.finish(
        "order",
        t,
        b,
        board=meter,
        check=pin,
        verified=True,
        results=counts,
        serving="cpu",
        verified_cpu=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
