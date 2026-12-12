"""One calibrated context reader reusing the deployed assistant, including its visual field."""

import argparse
from dataclasses import asdict
import gzip
import json
import os
import resource
import statistics
import time

import cv2
import torch
from radial.stream_contextual import Context
from radial.stream_unified import Model
from research import fit_stream_context as original
from research.package_stream_chat import checked as package, CERT, DEPLOY
from research.stream_context_material import P, D, sha, frames, paths, write, read

PUBLIC = P / "assistant"
LOCAL = D / "assistant"
FIT = PUBLIC / "fit.json"
FREEZE = PUBLIC / "freeze.json"
SOURCES = {
    "dev": original.DEV,
    "test": "3d5183cc75eec04a10bd2515e8aa4f698a97c9558d2299d8a59c9effcf9981ed",
}
PINS = {
    PUBLIC / "plan.md": "e44ed945c0e118886f557ce24348f29377a404563f3f7598fd1f198747afdb04",
    CERT: "731e0e21ccaf0ccb2af08dc2229649c5fc803c1b70058784c5fe3d49798bf390",
    DEPLOY: "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608",
    original.FIT: "bd81b55a3a6dfe5eae12494470c3065a601c365a0973672a6e265c4de53433ad",
    original.SEALED: "4894056dc80a41d328b9e92fcf6998d1a7b3401ee03be5274cb99e64b10d252f",
    P / "test-result.json": "b0c4449d3db1bd45da40aad329cdb019406d68e26c9b3e818651e18c170609b5",
}


def binding():
    if not __debug__ or not all(sha(f) == v for f, v in PINS.items()):
        raise ValueError("Source or parent state changed")
    package(PINS[CERT])
    return {
        **original.checked(),
        **{str(k): v for k, v in PINS.items()},
        **{
            f: sha(f)
            for f in (
                "research/fit_stream_shared_context.py",
                "research/package_stream_chat.py",
                "radial/stream_unified.py",
                "radial/stream_field.py",
            )
        },
    }


def reader(a):
    if a.basis != "direct":
        raise ValueError("Expected the assistant in full precision")
    eye = a.model.camera.reader.sign.checked.detector
    ctx = Context(a.model.language, eye.encoder, eye.letters, a.joint)
    if ctx.language is not a.model.language or ctx.net is not eye.encoder:
        raise ValueError("Multiple models in memory")
    return ctx


def raw(split):
    return LOCAL / (split + "-scores.jsonl.gz")


@torch.inference_mode()
def run(split, pin):
    t = time.perf_counter()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    target = FIT if split == "dev" else FREEZE
    log = raw(split)
    if log.exists() or target.exists():
        raise FileExistsError(log)
    state = binding()
    weights = {}
    if split == "dev":
        if pin != PINS[CERT]:
            raise ValueError("Expected external package receipt")
    else:
        if pin != sha(FIT) or read(FIT)["bindings"] != state or read(FIT)["archive"] != sha(raw("dev")):
            raise ValueError("Different calibration")
        weights = read(FIT)["weights"]
    inputs = list(frames(split, SOURCES[split]))
    a, _ = Model.load(DEPLOY, expected=PINS[DEPLOY], with_shelf=False)
    context = reader(a)
    ready = time.perf_counter()
    error = 0.0
    costs = []
    LOCAL.mkdir(exist_ok=True)
    with log.open("xb") as fp, gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as z:
        for i, (source, donor) in enumerate(inputs):
            scores = dict(ordinal=i, donor=donor)
            for k, x in original.exchanges(source, inputs[donor][0]).items():
                start = time.perf_counter()
                guess = context.read(x, weights.get("full", (0.0, 0.0)))
                cost = time.perf_counter() - start
                values = original.arms(guess.factors, weights)
                if k == "original":
                    costs.append(cost)
                    if i < 8:
                        error = max(error, original.direct(context, x, guess.index, guess.factors))
                if weights and values["full"] != guess.character:
                    raise ValueError("Probability and physical read disagree")
                if guess.visual.strip_labels() != x or guess.index != 24:
                    raise ValueError("The proposal altered the input")
                scores[k] = dict(
                    factors=asdict(guess.factors),
                    decisions=values,
                    t=cost,
                    wire=guess.visual.fingerprint,
                )
            z.write(json.dumps(scores, ensure_ascii=False, allow_nan=False).encode() + b"\n")
            if (i + 1) % 32 == 0:
                print(split, i + 1, round(time.perf_counter() - t, 2), flush=True)
    weight = sha(log)
    print("Frozen scores", weight, flush=True)
    record = dict(
        bindings=state,
        archive=weight,
        source=SOURCES[split],
        rows=len(inputs),
        restore_and_inputs=ready - t,
        direct_max_nats=error,
        median=statistics.median(costs),
        invocation=os.environ.get("INVOCATION_ID"),
        parent=pin,
    )
    if split == "dev":
        record.update(original.opened(log, paths(split)[2], weight))
    if state != binding() or sha(log) != weight:
        raise ValueError("Changed during inference")
    record.update(
        seconds=time.perf_counter() - t,
        cpu=time.process_time(),
        peak_kib=resource.getrusage(0).ru_maxrss,
    )
    write(target, record)
    print(target, sha(target), record.get("weights"), record.get("development"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=tuple(SOURCES))
    parser.add_argument("pin")
    run(**vars(parser.parse_args()))
