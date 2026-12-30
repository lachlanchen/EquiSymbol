"""Seal four free responses per original scan before the new grade join."""

from __future__ import annotations
import gc
import os
import sys
import torch
import json
from pathlib import Path
from time import perf_counter
from research.page_memory import documents as d, seal as prior
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from .memory import observe, SWITCHES

PLAN = "5b3251470f796bed21e0da2295003c907a902e9c847cc67eb3aa00a23534a408"
PUBLIC = Path("evidence/stream-v1/field-communication")
PRIVATE = Path(".local/stream-v1/field-communication")
OUT = PUBLIC / "responses.json"
ROWS = PRIVATE / "responses.gz"
IMAGES = PRIVATE / "marks.zip"
CODE = ("memory.py", "emit.py")
BIND = ("id", "page", "index", "clean", "document", "query", "pixels")


def bind(pin):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Check the study design")
    seal = prior.verified(pin)
    b = seal["bindings"]
    return dict(
        plan=PLAN,
        source=pin,
        documents=b["documents"],
        model=b["model"],
        code={k: sha(Path(__file__).with_name(k)) for k in CODE},
    )


def data(binding):
    info, anchors, _ = d.saved(binding["documents"])
    assert info["bindings"]["model"] == binding["model"]
    items = d.seal.products(read(d.seal.OUT)["binding"])
    for i, (x, row) in enumerate(zip(items[0], anchors, strict=True)):
        assert i == x["index"] and all(
            x[k] == row[k] for k in ("id", "page", "index", "donor")
        )
    return items, anchors, info["bindings"]["prior"]


def endpoint(a):
    # Score calibration can shift by an ulp. Demand the signatures of both
    # streams, all addresses, the camera, actual reply and its termination.
    return {k: v for k, v in a.items() if k not in {"score", "probability", "logit"}}


def validate(x, a, frozen):
    assert {k: x[k] for k in BIND} == a["source"]
    assert set(a["answers"]) == set(a["checks"]) == set(SWITCHES)
    root = a["answers"]["11"]
    assert endpoint(root) == endpoint(frozen["outputs"]["page"]["auto"])
    for key in SWITCHES:
        check = a["checks"][key]
        y = a["answers"][key]
        assert y["camera"] == root["camera"]
        assert all(
            check[k] == a["checks"]["11"][k]
            for k in ("windows", "marks", "repeated", "vote_error")
        )
        assert (
            0 <= check["vote_error"] < 3e-6
            and 0 <= check["slot_error"] < 2e-11
            and 0 <= check["view_error"] < 1e-4
        )
        if y["camera"] == "scan" and y["status"] == "ok":
            assert y["windows"] == check["windows"] > 0
        if check["windows"] < 2:
            assert endpoint(y) == endpoint(root)


def conditions(rows):
    checks = [c for x in rows for c in x["checks"].values()]
    first = [x["checks"]["11"] for x in rows]
    assert len(rows) == d.e.N == 5349
    return dict(
        questions=len(first),
        responses=len(checks),
        bypass=sum(c["windows"] == 0 for c in first),
        single=sum(c["windows"] == 1 for c in first),
        multiple=sum(c["windows"] >= 2 for c in first),
        marks=sum(c["marks"] for c in first),
        repeated=sum(c["repeated"] for c in first),
        maximum={
            k: max(c[k] for c in checks)
            for k in ("windows", "vote_error", "view_error", "slot_error")
        },
    )


@torch.inference_mode()
def collect(model, store, items, anchors, t):
    rows, blobs, views = items[:3]
    out = [None] * len(rows)
    for j, (pid, subset) in enumerate(d.doc.index(rows).items(), 1):
        raw = blobs[pid]
        sheet = d.doc.reconstruct(raw, views[pid])
        site = d.records.route(raw, model)
        assert subset[0]["pixels"] == views[pid]["pixels"]
        frame = d.View(
            site["camera"], sheet if site["camera"] == "scan" else raw, site["logit"]
        )
        for x in subset:
            i = x["index"]
            assert out[i] is None and x["query"] == d.doc.plane.signature(
                d.doc.plane.picture_query(x["question"])
            )
            answers, checks = {}, {}
            for code in SWITCHES:
                with observe(model.scans.net, code) as check:
                    pred = model.read_view(x["question"], frame)
                    answers[code] = d.record(pred, store)
                checks[code] = check
            out[i] = dict(
                source={k: x[k] for k in BIND}, answers=answers, checks=checks
            )
            validate(x, json.loads(json.dumps(out[i])), anchors[i])
        if j % 128 == 0:
            print("pages", j, "elapsed", round(perf_counter() - t, 1), flush=True)
            d.c.device_cost(t)
    return out


def main(pin):
    os.umask(0o077)
    _, t = d.c.setup((OUT, ROWS, IMAGES), cpu=False)
    binding = bind(pin)
    items, anchors, _ = data(binding)
    gc.collect()
    with d.job(0.73) as run:
        assert run.world == 1
        start = d.energy(run.gpus)
        model = d.release.restore(read(d.release.OUT), "page", run.device, capture=True)
        with d.witness.Store(IMAGES, True) as store:
            rows = collect(model, store, items, anchors, t)
        cost = d.c.device_cost(t)
        assert cost["cgroup_peak"] <= 16 << 30
        hashes = dict(images=sha(IMAGES), rows=save_rows(ROWS, rows))
        assert list(load_rows(ROWS, hashes["rows"])) == rows
        write(
            OUT,
            dict(
                bindings=binding,
                checks=conditions(rows),
                files=hashes,
                board=[start, d.energy(run.gpus)],
                cost=d.c.device_cost(t),
                complete=True,
            ),
        )
        print("sealed", conditions(rows), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
