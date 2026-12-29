"""Single-request visual deployments with unmodified scores and post-clock optical traces."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from equisymbol import page_reflow as lens, window_system as camera
from research.reading_windows import emit as e, general

from . import study as s, pictures as p
from .study import c, old

METHODS = (*s.ARMS, "typed", "general")


def parameters(arm, book):
    cal = old.read("calibrate", s.CAL)
    assert old.file(cal, "release.json") == old.W / "release.json"
    assert cal["files"]["release.json"] == s.PIN
    if arm == "general":
        return e.parameters("general", cal)
    primary, meta = e.parameters("joint", cal)
    if arm not in ("original", "typed"):
        args = {"spaces": arm != "separate"}
        if arm != "flow":
            fit = "point" if arm == "point" else "region"
            path = fit + ".safetensors"
            args["camera"] = s.file(book[fit], path)
            args["sha256"] = book[fit]["final"]
        primary = lens.adapt(primary, **args)
        meta.update(spaces=args["spaces"], camera=args.get("sha256"))
    return primary, meta


def label(arm):
    return "read-" + arm


def files(arm):
    return (arm + ".gz", arm + ".zip")


def bindings():
    return [
        *e.inputs(),
        old.R / "general.py",
        s.R / "pictures.py",
        s.R / "write.py",
        s.E / "page_reflow.py",
        *(s.path(k) for k in ("pictures", "point", "region")),
    ]


def inputs(images, point, region):
    book = {
        name: s.read(name, pin)
        for name, pin in (("pictures", images), ("point", point), ("region", region))
    }
    x, y, z = book.values()
    assert x["preflight"] == y["preflight"] == z["preflight"]
    assert (
        z["comparison"] == [point]
        and y["initial"] == z["initial"]
        and y["jitter"] == z["jitter"]
    )
    return book


@torch.inference_mode()
def native(net, paper, question):
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        view = camera.observe(net.system, question, paper)
    except (ValueError, ArithmeticError) as er:
        torch.cuda.synchronize()
        return (
            dict(
                failure="input/" + type(er).__name__,
                detail=str(er),
                elapsed=perf_counter() - start,
            ),
            None,
            None,
        )
    found = net.select(view)
    item = found.proposal
    shown = item.spelling()
    blob = dict(
        original=e.prior.serialize(item.evidence),
        working=e.prior.serialize(item.visual),
    )
    result = dict(
        failure=None,
        n=len(view.original),
        q=len(view.question),
        picture=view.photographed,
        left=item.left,
        right=item.right,
        boxes=item.boxes,
        spelling=shown.text,
        holes=list(shown.holes),
        probability=item.probability,
        rank=found.score,
        threshold=found.cutoff,
        channel=found.language,
        best=found.view,
        rows=found.rows,
        released=found.accepted,
        probability_empty=found.probability_empty,
    )
    torch.cuda.synchronize()
    result["elapsed"] = perf_counter() - start
    return result, blob, view.original


def collect(net, arm, book):
    stream, archive = files(arm)
    counts = Counter()
    seen = set()
    optics = {}
    record = {}

    def run(out):
        for meta, paper, question in p.requests(book["pictures"], arm):
            if arm == "general":
                result, blob = e.submit(arm, net, paper, question, meta["language"])
                e.prior.packet(arm, out, seen, paper, result, blob)
                line = general.store(meta, result)
            else:
                result, blob, field = native(net, paper, question)
                e.prior.packet(arm, out, seen, paper, result, blob)
                assert set(meta).isdisjoint(result)
                line = dict(meta, **result)
                if field is not None and result["picture"]:
                    extras = getattr(net.system, "extra", ())
                    assert len(field) == result["n"]
                    # Keep one question-independent positional record for each image.
                    data = np.column_stack(
                        [field.boxes, field.choices, np.zeros(len(field), np.int32)]
                    ).astype("<i4")
                    data[list(extras), 5] = 1
                    raw = data.tobytes()
                    sha = c.digest(raw)
                    if meta["image"] not in optics:
                        optics[meta["image"]] = sha
                        if sha not in seen:
                            out.writestr(sha, raw)
                            seen.add(sha)
                    else:
                        assert optics[meta["image"]] == sha
                    line["optical"] = sha
                    line["inserted"] = len(extras)
            k = "failed" if result["failure"] else "returned"
            counts["/".join([meta["kind"], meta["language"], meta["view"], k])] += 1
            if sum(counts.values()) % 128 == 0:
                print(arm, sum(counts.values()), len(seen), flush=True)
            yield line

    start = perf_counter()

    def visit(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            record[stream] = c.rows(s.W / stream, run(z))

    record[archive] = c.install(s.W / archive, visit)
    seconds = perf_counter() - start
    q = book["pictures"]["questions"]
    assert sum(counts.values()) == (q * 3 if arm in s.ARMS else q - 512)
    return dict(
        files=record,
        calls=sum(counts.values()),
        counts=counts,
        wall=seconds,
        packets=len(seen),
        traced=len(optics),
    )


def main(arm, images, point, region):
    assert arm in METHODS
    stage = label(arm)
    t, b = s.begin(stage, *bindings(), gpu=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    book = inputs(images, point, region)
    board = s.energy.energy()
    start = perf_counter()
    net, meta = parameters(arm, book)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    warm = e.warm("general" if arm == "general" else "joint", net)
    data = collect(net, arm, book)
    s.finish(
        stage,
        t,
        b,
        board=board,
        pictures=images,
        point=point,
        region=region,
        method=arm,
        load=seconds,
        system=meta,
        warm=warm,
        **data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
