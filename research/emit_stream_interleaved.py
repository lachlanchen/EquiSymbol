"""Emit four free answers per input. Only raster banks and prompts are read."""

from __future__ import annotations
from pathlib import Path
import argparse
from hashlib import sha256
import os
import resource
import time

import cv2
import numpy as np
import torch
from radial.stream_atlas import normalize, luminance, features
from radial.stream_interleaved import Keys
from radial.stream_codec import LIMIT as KNOWN, END, V
from radial.stream_local_words import Bound
from radial.stream_mix_decode import Decoder, Prompt
from radial.stream_batch import Parallel, Prompt as Query
from radial.stream_factor_code import Factors
from research.stream_runtime import job
from research.stream_exam_kit import restore, save_rows
from research.stream_interleaved_panel import (
    SELECTION,
    ATLAS,
    receipt,
    PUBLIC,
    EVALDIR,
    LIMIT,
    validate,
    images,
    requests,
    write,
    sha,
)
from research.train_stream_interleaved import load_reader, load_fit

NAMES = ("visual", "hidden", "handles", "parent")
FREEZE = PUBLIC / "freeze.json"
NEAREST = EVALDIR / "nearest.jsonl.gz"
BOUND = tuple(
    map(
        Path,
        (
            "research/emit_stream_interleaved.py",
            "research/grade_stream_interleaved.py",
            "radial/stream_batch.py",
            "radial/stream_local_words.py",
            "radial/stream_mix_decode.py",
            "radial/stream_interleaved.py",
            "radial/stream_factor_code.py",
            "radial/stream_pointer.py",
            "radial/stream_weave.py",
            "tests/test_emit_stream_interleaved.py",
        ),
    )
)


def sources():
    return {str(p): sha(p) for p in BOUND}


def path(arm):
    if arm not in NAMES:
        raise ValueError("Invalid branch")
    return EVALDIR / (arm + ".answers.jsonl.gz")


def prepare(rows, arm):
    key = "handles" if arm in ("handles", "parent") else "visual"
    return [Bound(tuple(row[key]), (), tuple(row["objects"])) for row in rows]


def batches(records):
    # Stable grouping retains identical handle prompts in the same length bins.
    order = sorted(range(len(records)), key=lambda j: len(records[j].prompt))
    a = 0
    while a < len(order):
        b = min(a + 64, len(order))
        while (b - a) * (len(records[order[b - 1]].prompt) + LIMIT) > 8192:
            b -= 1
        yield order[a:b]
        a = b


class FieldComparison:
    """At each visited state, repeat only the key product without a basis change."""

    def __init__(self, adapter):
        self.inner = adapter
        self.training = adapter.training
        self.eyes = adapter.eyes
        self.keys = adapter.keys
        self.states = adapter.states
        self.deltas = []

    def score(self, table, h, keys, edit=None):
        if edit is not None:
            raise ValueError("No interventions during original generation")
        active = self.inner.score(table, h, keys)
        check = self.inner.score(table, h, Keys(keys.values, keys.occurrences))
        alias = keys.occurrences.present
        error = (check.slots - active.slots).masked_fill(~alias, 0).abs().amax(-1)
        a, p = active.best()
        b, q = check.best()
        self.deltas.append(torch.stack((error, (p - q).abs(), (a != b).float()), -1))
        return active

    def pop(self, events):
        d = torch.stack(self.deltas, 1).cpu().numpy()
        self.deltas = []
        return [
            dict(
                slot_error=float(z[: len(action), 0].max()),
                logp_error=float(z[: len(action), 1].max()),
                mode_changes=int(z[: len(action), 2].sum()),
            )
            for z, action in zip(d, events, strict=True)
        ]


class Feedback:
    def __init__(self):
        self.code = Factors(V + KNOWN)
        self.count = 0

    def __call__(self, t, selected, ended):
        # Keep the actual action in the causal path, including a copy.
        record = self.code.recover(self.code.pack(selected.tolist()))
        if any(a or b for a, b in record.errors):
            raise RuntimeError("Damaged carrier")
        self.count += len(record.ids) - int(ended.sum())
        return selected.new_tensor(record.ids)


def base_reply(head, group):
    ask = [Query.make(r.prompt, [k < KNOWN for k in r.prompt]) for r in group]
    return [line.ids for line in head.many(ask, limit=LIMIT, wire=False, requests=False)]


def nearest_only(rows, bank):
    """Baseline knows the two columns and query location, never their classes."""
    records = prepare(rows, "visual")
    matrix = []
    ids = []
    for i, r in enumerate(records):
        if len(r.positions) != 17:
            continue
        array = [r.objects[r.prompt[t] - V] for t in r.positions]
        matrix.append(array)
        ids.append(i)
    if not matrix:
        return []
    z = bank[torch.tensor(matrix, device=bank.device)]
    s = (z[:, ::2, :][:, :8] * z[:, 16:17, :]).sum(-1)
    out = []
    for i, k, similar in zip(ids, matrix, s.cpu().tolist(), strict=True):
        winner = int(np.argmax(similar))
        out.append(dict(id=i, row=winner, object=k[2 * winner + 1], similar=similar))
    return out


def reference_stop(ids):
    if not ids:
        raise ValueError("Empty prediction")
    if ids[-1] == END:
        return "eos"
    if END < ids[-1] < V:
        return "control"
    if len(ids) != LIMIT:
        raise ValueError("Unfinished answer")
    return "cap"


@torch.inference_mode()
def emit(name, sys, adapted, documents, bank):
    if name not in NAMES:
        raise ValueError("Wrong arm")
    records = prepare(documents, name)
    observer = None
    wire = Feedback()
    if name == "parent":
        head = Parallel(sys.net, sys.codec, sys.head)
    else:
        if name in ("visual", "hidden"):
            observer = FieldComparison(adapted)
        head = Decoder(sys.net, observer or adapted)
    result = [None] * len(records)
    duration = 0.0
    calls = 0
    device = next(sys.net.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    for group in batches(records):
        sample = [records[k] for k in group]
        onset = time.monotonic()
        if name == "parent":
            answers = base_reply(head, sample)
        else:
            prompt = Prompt.from_bound(sample, device, bank if observer else None)
            answers = head.generate(prompt, LIMIT, field=True, hide=name == "hidden", wire=wire)
        duration += time.monotonic() - onset
        if observer:
            drift = observer.pop(answers)
        else:
            drift = [None] * len(sample)
        for i, ids, agreement in zip(group, answers, drift, strict=True):
            result[i] = dict(id=i, actions=list(ids), stop=reference_stop(ids), basis=agreement)
        calls += 1
        if calls % 20 == 0:
            print(name, calls, round(duration, 3), flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.monotonic() - start
    actions = sum(len(x["actions"]) for x in result)
    if name != "parent" and actions != wire.count:
        raise RuntimeError("Missing feedback action")
    return result, dict(
        calls=calls,
        seconds=seconds,
        decoding_and_audit=duration,
        steps=actions,
        feedback=wire.count,
        requests=len(result),
    )


def collect(external):
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    start = time.monotonic()
    cv2.setNumThreads(1)
    panel = validate(external)
    code = sources()
    glyphs = images(panel)
    docs = requests(panel, glyphs)
    pins = panel["authorized"]
    lang = pins[str(SELECTION)]
    atlas = pins[str(ATLAS)]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with job(0.77) as owner:
        if owner.world != 1:
            raise ValueError("Use one board")
        device = owner.device
        system = restore("chosen", lang, device)
        add = {
            k: load_fit(k, pins[str(receipt(k))], lang, atlas, system.net.cfg, device)
            for k in ("visual", "handles")
        }
        eye = load_reader(atlas, device)
        planes = np.stack([normalize(luminance(g)) for g in glyphs])
        desc = features(eye.model, torch.from_numpy(planes), eye.views, cap=256)
        identity = sha256(desc.cpu().numpy()).hexdigest()
        nearest = nearest_only(docs, desc)
        output = save_rows(NEAREST, nearest)
        print(
            "loaded",
            len(docs),
            len(glyphs),
            len(nearest),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        logs = {}
        for k in NAMES:
            model = add["visual" if k == "hidden" else "handles" if k == "parent" else k]
            r, stats = emit(k, system, model, docs, desc)
            logs[k] = dict(**stats, sha256=save_rows(path(k), r))
            print(k, logs[k], flush=True)
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 * 2**30 or time.monotonic() - start > 6000:
            raise RuntimeError("Outside registered inference ceiling")
        if code != sources() or panel != validate(external):
            raise ValueError("Input changed during free generation")
        write(
            FREEZE,
            dict(
                requests=external,
                sources=code,
                base=system.census(),
                nearest=output,
                descriptors=identity,
                blank=int((planes.sum((1, 2)) == 0).sum()),
                outputs=logs,
                precision="float32",
                board=torch.cuda.get_device_name(),
                seconds=time.monotonic() - start,
                peak=peak,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                invocation=os.environ.get("INVOCATION_ID"),
            ),
        )
    print(FREEZE, sha(FREEZE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel")
    collect(parser.parse_args().panel)
