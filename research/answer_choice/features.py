"""Only request pixels and the same single-image user turn reach the trunk."""

from io import BytesIO
import sys

import torch
import numpy as np
from equisymbol.visual_dialogue import choice as a, ink, session, prompt, runtime
from research.visual_dialogue import common as c
from . import choose as d

BUDGET = 2560
FEATURES = d.W / "features"
PHASES = ("fit", "review")


def pins(plan, source):
    return {
        **c.common(),
        **d.bindings(),
        **c.pins(
            [d.R / (name + ".py") for name in ("features", "fit", "grade")]
            + [
                c.M / (name + ".py")
                for name in (
                    "choice",
                    "network",
                    "session",
                    "layout",
                    "prompt",
                    "runtime",
                )
            ]
            + ["research/stream_runtime.py"]
        ),
        str(d.E / "method.md"): plan,
        str(d.E / "sources.json"): source,
    }


def restore(part, seal, plan, source):
    if part not in PHASES:
        raise ValueError(part)
    rec = c.read(d.E / (part + "-features.json"), seal)
    if rec["part"] != part or rec["bindings"] != pins(plan, source):
        raise ValueError("Changed feature graph")
    c.verify(rec["bindings"])
    data = c.read(FEATURES / (part + ".json"), rec["ledger"])
    with np.load(
        c.check(FEATURES / (part + ".npz"), rec["values"]), allow_pickle=False
    ) as z:
        hidden = z["hidden"]
        geometry = z["geometry"]
    assert hidden.shape == (len(data), a.WIDTH) and geometry.shape == (len(data), 6)
    assert np.isfinite(hidden).all() and np.isfinite(geometry).all()
    return rec, data, hidden, geometry


def variants(part, row):
    if part == "fit":
        (view,) = row["pictures"]
        return (view,)
    return (
        ("clean", "shift", "upload")
        if row["source"] == "transfer"
        else ("clean", "shift")
    )


def picture(model, r, v):
    base = "shift" if v == "upload" else v
    pin = r["pictures"][base]
    if not pin:
        return None
    pic = d.draw(r, base == "shift")
    assert ink.visual_hash(pic) == pin
    if v == "upload":
        f = BytesIO()
        pic.save(f, format="PNG")
        # Match the same automatic image entry as a real session.
        try:
            view = session.show(model.proc, model.detector, f.getvalue(), prompt.ASK)
        except ValueError:
            return None
        pic = view.picture
        req = a.make(model.proc, pic, view.plane)
    else:
        req = a.make(model.proc, pic)
    return req, ink.visual_hash(pic), a.geometry(pic, req)


@torch.inference_mode()
def compute(model, part, rows):
    records = []
    vectors = []
    sizes = []
    queue = []

    def flush():
        queue.sort(key=lambda pair: len(pair[1].ids))
        while queue:
            end = 1
            while (
                end < min(32, len(queue))
                and (end + 1) * len(queue[end][1].ids) <= BUDGET
            ):
                end += 1
            idx, jobs = zip(*queue[:end], strict=True)
            h = a.extract(model, jobs)
            for slot, vector in zip(idx, h, strict=True):
                vectors[slot] = vector
            del queue[:end]

    for i, row in enumerate(rows):
        for view in variants(part, row):
            rec = picture(model, row, view)
            k = len(records)
            tag = dict(i=i, view=view, key=row["key"], rgb=None, tokens=0)
            records.append(tag)
            vectors.append(np.zeros(a.WIDTH, dtype=np.float32))
            sizes.append([0.0] * 6)
            if rec:
                request, tag["rgb"], sizes[-1] = rec
                tag["tokens"] = len(request.ids)
                queue.append((k, request))
                if len(queue) >= 96:
                    flush()
        if i % 1024 == 0:
            print(i, len(rows), len(records), flush=True)
    flush()
    return records, np.stack(vectors), np.array(sizes, dtype=np.float64)


def main(part, plan, source, fit=None):
    if part not in PHASES or bool(fit) != (part == "review"):
        raise ValueError("Wrong phase")
    start = c.start()
    bound = pins(plan, source)
    c.verify(bound)
    rows = d.inputs(source, part)
    if fit:
        from .fit import release

        parent = release(fit, plan, source)
    with runtime.machine("0") as dev:
        model = runtime.load("untouched", device=dev)
        if fit:
            assert parent["model"] == model.about
        records, h, g = compute(model, part, rows)
        peak = torch.cuda.max_memory_allocated()
        assert peak < 19 << 30 and (part != "fit" or all(r["rgb"] for r in records))
    vals = c.install(
        FEATURES / (part + ".npz"), lambda f: np.savez(f, hidden=h, geometry=g)
    )
    ledger = c.save(FEATURES / (part + ".json"), records)
    counts = dict(
        rows=len(records),
        missing=sum(r["rgb"] is None for r in records),
        positions=sum(r["tokens"] for r in records),
    )
    receipt = dict(
        part=part,
        bindings=bound,
        trained=fit,
        ledger=ledger,
        values=vals,
        counts=counts,
        model=model.about,
        peak=peak,
        cost=c.cost(start),
    )
    print(counts, c.save(d.E / (part + "-features.json"), receipt))


if __name__ == "__main__":
    main(*sys.argv[1:])
