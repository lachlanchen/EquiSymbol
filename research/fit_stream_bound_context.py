"""Reread the sealed contextual cases with a wider, bounded proposal rule."""

import gzip
import json
import os
import resource
import statistics
import sys
import time
from dataclasses import asdict

import cv2
import torch

from radial.stream_bound_context import BoundedContext, COEFFICIENTS
from research import fit_stream_shared_context as shared
from research.stream_context_material import read, write, frames, sha

PUBLIC = shared.PUBLIC / "wide"
LOCAL = shared.LOCAL / "wide"
FIT = PUBLIC / "dev.json"
FREEZE = PUBLIC / "freeze.json"
FIRST = PUBLIC / "plan.md"
PINS = {
    FIRST: "d7d28c81a98169b1c3ecaf8a5544485f0436ace7a9a5454c1418e5b39c45a848",
    shared.FIT: "51278c82ef82cf9568d873242d5cd217a4e9722b98e1fa4b52ce29806285a318",
    shared.FREEZE: "722274ef2e1de33c705003b305792730b4b42bac6acecd8c1d1a1378eff97242",
    shared.PUBLIC / "result.json": "b1154b831414be79bf8895b60890968e6258c3928e2855b9cf4aa33d83d6d486",
}


def raw(split):
    if split not in shared.SOURCES:
        raise ValueError("Unknown split")
    return LOCAL / (split + ".jsonl.gz")


def binding():
    if not __debug__ or any(sha(k) != v for k, v in PINS.items()):
        raise ValueError("Study or prior model changed")
    return {
        **shared.binding(),
        **{
            str(p): sha(p)
            for p in [
                *PINS,
                "research/fit_stream_bound_context.py",
                "radial/stream_bound_context.py",
                "radial/stream_language.py",
                "radial/stream_contextual.py",
            ]
        },
    }


def attach(a):
    old = shared.reader(a)
    return BoundedContext(old.language, old.net, old.letters, old.joint)


@torch.inference_mode()
def main(split, pin):
    t = time.perf_counter()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    path = raw(split)
    dest = FIT if split == "dev" else FREEZE
    state = binding()
    if split == "test":
        if pin != sha(FIT) or read(FIT)["bindings"] != state or read(FIT)["archive"] != sha(raw("dev")):
            raise ValueError("Need original development closure")
    elif pin != PINS[FIRST]:
        raise ValueError("Expected preregistration")
    if path.exists() or dest.exists():
        raise FileExistsError(path)
    LOCAL.mkdir(exist_ok=True)
    weights = read(shared.FIT)["weights"]
    if tuple(weights["full"]) != COEFFICIENTS:
        raise ValueError("Unexpected weights")
    inputs = list(frames(split, shared.SOURCES[split]))
    a, _ = shared.Model.load(shared.DEPLOY, expected=shared.PINS[shared.DEPLOY], with_shelf=False)
    context = attach(a)
    times = []
    max_err = 0
    ready = time.perf_counter()
    with path.open("xb") as fp, gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as z:
        for i, (source, donor) in enumerate(inputs):
            row = dict(ordinal=i, donor=donor)
            for name, x in shared.original.exchanges(source, inputs[donor][0]).items():
                start = time.perf_counter()
                v = context.read(x, weights["full"])
                duration = time.perf_counter() - start
                f = v.factors
                pred = shared.original.arms(f, weights)
                if pred["full"] != v.character or v.visual.strip_labels() != x or v.index != 24:
                    raise ValueError("Wire/decision drift")
                row[name] = dict(
                    factors=asdict(f),
                    check=f.certificate(),
                    wire=v.visual.fingerprint,
                    decisions=pred,
                    t=duration,
                )
                if name == "original":
                    times.append(duration)
                    if i < 8:
                        max_err = max(max_err, shared.original.direct(context, x, v.index, f))
            z.write(json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n")
            if (i + 1) % 32 == 0 or i == 0:
                print(split, i + 1, round(time.perf_counter() - t, 3), flush=True)
    h = sha(path)
    if binding() != state:
        raise ValueError("Input changed")
    write(
        dest,
        dict(
            archive=h,
            parent=pin,
            source=shared.SOURCES[split],
            n=len(inputs),
            bindings=state,
            weights=weights,
            max_nats=max_err,
            median=statistics.median(times),
            read_and_restore=ready - t,
            invocation=os.environ.get("INVOCATION_ID"),
            cpu=time.process_time(),
            wall=time.perf_counter() - t,
            peak_kib=resource.getrusage(0).ru_maxrss,
        ),
    )
    print("sealed", dest, sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
