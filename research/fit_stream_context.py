"""Sealed posterior calibration and the official masked-context prediction pass."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import resource
import statistics
import time

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from radial.glyph_sign import Sign
from radial.ink_model import restore_language
from radial.stream_contextual import Context, Factors
from radial.stream_codec import START
from radial.stream_folio import Folio
from research.stream_context_material import (
    D,
    P,
    PLAN,
    OPT,
    EVIDENCE,
    FIT,
    TARGET,
    read,
    write,
    sha,
    paths,
    frames,
    joint,
)

DEV = "46328518b64fa286065154f7ea4cc2f6853f0bdbd1ee6aee89c049896dfa16a3"
TRAIN = EVIDENCE / "pretrain/initial.json"
CHECKPOINT = Path(".local/stream-v1/corpus-training/checkpoints/language-057344.safetensors")
MODEL = TARGET / "sign.safetensors"
PARAMS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
SEALED = P / "freeze.json"
BASE = {
    PLAN: "222a691cf830f5a1a54ef9d446750805d61c6fcfc5fad0d6c03299e70bf727ba",
    TRAIN: "7b44ba006c0ed6b4363b169b9b9af64518f4064a7f8cfff6d485e5e7c2d16209",
    CHECKPOINT: "5ec63dce4bc0a0d3434128cf1082a084af2042493ee109236d4460f061165d38",
    OPT / "fit.json": "88a2612f9feff26861eb16112a58a5b3088db6f71d1903c28f3001f3362c132b",
    MODEL: "74e7db588116a90a8f281caebad00a296974b2276f721ab37950d181e69f9a5e",
    TARGET / "alphabet.json": "7c8231d65ac82b995d7dffc9987b12d96df7da377e6ce8e899996bac32c676f0",
    paths("dev")[0]: DEV,
}
SOURCES = (
    "research/fit_stream_context.py",
    "research/stream_context_material.py",
    "radial/stream_contextual.py",
    "radial/stream_language.py",
    "radial/stream_atlas.py",
    "radial/ink_model.py",
    "radial/glyph_sign.py",
    "radial/glyph_pixels.py",
)


def checked():
    if not __debug__ or any(sha(k) != v for k, v in BASE.items()):
        raise ValueError("Wrong model")
    return {**{str(k): v for k, v in BASE.items()}, **{k: sha(k) for k in SOURCES}}


def model():
    layer, codec = joint()
    lang, a = restore_language(CHECKPOINT, read(TRAIN)["config"], BASE[CHECKPOINT])
    assert a is None
    labels = read(TARGET / "alphabet.json")
    lens = Sign(len(labels))
    lens.load_state_dict(load_file(str(MODEL)), strict=True)
    return Context(lang, lens.eval(), labels, layer)


@torch.inference_mode()
def direct(reader, x, i, factors):
    # Cells on the wire have no labels. Recover their canonical pixels first.
    left = reader.joint.transfer(x.take(range(i)))[0].cells.project()
    right = reader.joint.transfer(x.take(range(i + 1, len(x))))[0].cells.project()
    first = 1 + len(reader.words.encode(left))
    worst = 0.0
    for char, v, w in zip(factors.chars, factors.given_left, factors.given_right, strict=True):
        ids = [START, *reader.words.encode(left + char + right)]
        q = torch.tensor([ids])
        full = reader.language(q[:, :-1])[0].double().log_softmax(-1)
        answer = full.gather(1, q[0, 1:, None]).flatten()
        cut = first - 1 + len(reader.words.encode(char))
        worst = max(
            worst, abs(float(answer[first - 1 : cut].sum()) - v), abs(float(answer[cut:].sum()) - w)
        )
    if worst > 2e-4:
        raise ValueError(f"Cached likelihood disagrees {worst}")
    return worst


def exchanges(an, bn):
    def take(x, y):
        return Folio((*x.cells[:24], y.cells[24], *x.cells[25:]))

    return dict(original=an, other_text=take(bn, an), other_image=take(an, bn))


def arms(f, chosen):
    return {name: f.chars[f.output(z)[0]] for name, z in chosen.items()}


def read_rows(path):
    with gzip.open(path, "rt") as z:
        yield from map(json.loads, z)


def candidates(features, ref, causal):
    def value(t):
        a, b = t
        found, hit, nll = 0, 0, []
        for f, row in zip(features, ref, strict=True):
            gold = row["head"]
            raw = np.array(f.vision) + a * np.array(f.given_left) + b * np.array(f.given_right)
            i = int(raw.argmax())
            hit += f.chars[i] == gold
            if gold in f.chars:
                found += 1
                nll.append(float(np.logaddexp.reduce(raw) - raw[f.chars.index(gold)]))
        return dict(weights=[a, b], correct=hit, found=found, nll=math.fsum(nll) / found)

    return sorted(
        [value((a, b)) for a in PARAMS for b in ((0.0,) if causal else PARAMS)],
        key=lambda r: (-r["correct"], r["nll"], sum(r["weights"]), r["weights"][1]),
    )


def opened(archive, keys, weight):
    if sha(keys) != read(paths("dev")[0])["references"] or sha(archive) != weight:
        raise ValueError("Wrong calibration data")
    gold = read(keys)
    blind = list(read_rows(archive))
    feats = [Factors(**r["original"]["factors"]) for r in blind]
    grid = {name: candidates(feats, gold, name == "causal") for name in ("causal", "full")}
    best = {k: v[0]["weights"] for k, v in grid.items()}
    results = Counter()
    for g, rec in zip(gold, blind, strict=True):
        for k in ("original", "other_text", "other_image"):
            f = Factors(**rec[k]["factors"])
            outcome = arms(f, best)
            if k == "original":
                outcome.update(visual=f.chars[0], prefix=f.next_char)
                results["in_union"] += g["head"] in f.chars
            for mode, v in outcome.items():
                results[k + "." + mode] += v == g["head"]
            for name, z in best.items():
                a, b = z
                y = np.array(f.vision) + a * np.array(f.given_left) + b * np.array(f.given_right)
                assert outcome[name] == f.chars[int(y.argmax())]
    assert results["original.full"] == grid["full"][0]["correct"]
    return dict(dev_grid=grid, weights=best, development=results)


@torch.inference_mode()
def run(split="dev", pin=DEV):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    t = time.perf_counter()
    pins = checked()
    doc, _, key = paths(split)
    target = FIT if split == "dev" else SEALED
    log = D / (split + "-scores.jsonl.gz")
    if target.exists() or log.exists():
        raise FileExistsError(log)
    weights = {}
    if split == "test":
        r = read(doc)
        if r["bindings"][str(FIT)] != sha(FIT) or read(FIT)["bindings"] != pins:
            raise ValueError("Different scorer")
        weights = read(FIT)["weights"]
    elif pin != DEV:
        raise ValueError("Changed development set")
    inputs = list(frames(split, pin))
    agent = model()
    ready = time.perf_counter()
    prim = []
    error = 0.0
    with log.open("xb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as z:
        for i, (f, j) in enumerate(inputs):
            scores = dict(ordinal=i, donor=j)
            for k, x in exchanges(f, inputs[j][0]).items():
                tick = time.perf_counter()
                g = agent.read(x, weights.get("full", (0.0, 0.0)))
                cost = time.perf_counter() - tick
                values = arms(g.factors, weights)
                if k == "original":
                    prim.append(cost)
                    if i < 8:
                        error = max(error, direct(agent, x, g.index, g.factors))
                if weights:
                    assert values["full"] == g.character
                assert g.visual.strip_labels() == x and g.index == 24
                scores[k] = dict(
                    factors=asdict(g.factors), decisions=values, t=cost, wire=g.visual.fingerprint
                )
            z.write(json.dumps(scores, ensure_ascii=False, allow_nan=False).encode() + b"\n")
            if (i + 1) % 32 == 0:
                print(split, i + 1, "elapsed", round(time.perf_counter() - t, 1))
    weight = sha(log)
    print("predictions", weight)
    record = dict(
        bindings=pins,
        archive=weight,
        source=pin,
        rows=len(inputs),
        restore_and_inputs=ready - t,
        direct_max_nats=error,
        median=statistics.median(prim),
    )
    if split == "dev":
        record.update(opened(log, key, weight))
    if pins != checked():
        raise ValueError("Source changed")
    record.update(
        seconds=time.perf_counter() - t,
        cpu=time.process_time(),
        peak_kib=resource.getrusage(0).ru_maxrss,
    )
    write(target, record)
    print("final", sha(target), record.get("weights"), record.get("development"))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("split", choices=("dev", "test"))
    a.add_argument("pin")
    run(**vars(a.parse_args()))
