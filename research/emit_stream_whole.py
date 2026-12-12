"""Predict all 64 new pages without opening the corrected boxes or captions."""

import argparse
from dataclasses import asdict
from pathlib import Path
import gzip
import json
import time
import zipfile
import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_answers import respond
from radial.stream_drawing import Pointer
from radial.stream_folio import png
from radial.stream_unified import Model
from research.train_stream_whole import sources, ARM, BASE, FITTED, expense, model
from research.seal_stream_whole import PANELS, NEW, queries
from research.stream_whole_sources import D, P, selected, acquire, write, read, sha, hashed
from research.emit_stream_drawing import (
    CONFIG,
    PREVIEW,
    MAP,
    confirm,
    tools,
    variants,
    record_picture,
    picture,
)

FREEZE = P / "freeze.json"
LOG = D / "replies.jsonl.gz"
PIXELS = D / "images.zip"
ASK = D / "questions.json"
# model key, decoder, question source, page key
CONDITIONS = {
    "v1": ("prior", "frame", "typed", "ink"),
    "group": ("prior", "greedy", "typed", "ink"),
    "type": ("prior", "type", "typed", "ink"),
    "search": ("prior", "mass", "typed", "ink"),
    "v1photo": ("prior", "frame", "photo", "ink"),
    "v1reread": ("prior", "frame", "reread", "ink"),
    "v2greedy": ("original", "greedy", "typed", "ink"),
}
for weight, name in zip(ARM, ("full", "small"), strict=True):
    for keys in ("ink", "ordinal", "shift", "reverse"):
        CONDITIONS[name if keys == "ink" else name + "_" + keys] = (weight, "mass", "typed", keys)
    for q in ("photo", "reread"):
        CONDITIONS[name + "_" + q] = (weight, "mass", q, "ink")


def verify(pin):
    if not pin or sha(FITTED) != pin:
        raise ValueError("Missing external fit")
    r = read(FITTED)
    assert r["bindings"] == sources()
    for mode in ARM:
        assert sha(D / (mode + ".safetensors")) == r["arms"][mode]["state"]
    return {
        **confirm(BASE),
        **{
            str(f): sha(f)
            for f in (
                FITTED,
                Path("research/emit_stream_whole.py"),
                "radial/stream_factor_code.py",
                "radial/stream_answers.py",
                "research/seal_stream_whole.py",
                "research/stream_whole_questions.py",
            )
        },
    }


def restore(agent):
    base, _ = tools(agent)
    systems = {"prior": base}
    for arm in ARM:
        net = model(arm, read(FITTED)["arms"][arm]["dim"])
        net.load_state_dict(load_file(D / (arm + ".safetensors")), strict=True)
        systems[arm] = Pointer(base.caption_net, net.eval())
    return systems


def signals(agent, heads):
    meta = {}
    cache = {}
    for part in PANELS:
        for i in range(64):
            for q in queries(i, part):
                text, key = q["question"], q["prompt"]
                if key in meta:
                    continue
                photo = picture(text, q["language"])
                start = time.perf_counter()
                typed = agent.see(text).seen.folio.strip_labels()
                cost = time.perf_counter() - start
                start = time.perf_counter()
                cropped = agent.see(photo).seen
                read_s = time.perf_counter() - start
                reading = cropped.view.text
                imgs = cropped.folio.strip_labels()
                alt = agent.see(reading).seen.folio.strip_labels() if reading else None
                record = dict(
                    text=text,
                    lang=q["language"],
                    scan=hashed(png(photo)),
                    reading=reading,
                    typed=typed.fingerprint,
                    exact=reading == text,
                    source=imgs.fingerprint,
                    segments=len(imgs),
                    capture=read_s,
                    render=cost,
                    net={},
                )
                for name, m in heads.items():
                    timings = {}
                    for name2, pic in (("typed", typed), ("photo", imgs), ("reread", alt)):
                        t = time.perf_counter()
                        z = m.signals(pic) if pic and len(pic) <= 256 else None
                        timings[name2] = time.perf_counter() - t
                        cache[key, name, name2] = z
                    record["net"][name] = timings
                meta[key] = record
    assert len(meta) == 202
    write(ASK, meta)
    return cache


def issue(agent, mode, group, sig):
    if group is None:
        return dict(status="unavailable", indices=[])
    if sig is None:
        return dict(status="empty", indices=[])
    _, how, _, keys = CONDITIONS[mode]
    mem = group[keys]
    start = time.perf_counter()
    res = mem.select(sig) if how == "frame" else respond(mem, sig, scheme=how)
    if res is None:
        return dict(status="unresolved", indices=[], seconds=time.perf_counter() - start)
    final, receipt = agent.joint.transfer(res.visual.strip_labels())
    assert len(final.objects) == len(final.cells) == len(res.indices)
    answer = res.receipt()
    return dict(
        **answer,
        status="ok",
        wire=receipt["words"],
        physical=receipt["objects"],
        seconds=time.perf_counter() - start,
    )


def collect(agent, item, i, heads, cache, table, pictures, seen):
    p = acquire(item)
    start = time.perf_counter()
    obs = agent.see(p).seen
    mem = heads["prior"].bind(obs)
    cost = time.perf_counter() - start
    d = {}
    group = None
    if mem is not None:
        obs.verify()
        for g in mem.source.cells:
            record_picture(g, pictures, seen)
        d.update(
            vote=asdict(obs.vote),
            indices=mem.indices,
            raw=[dict(box=g.box, sha=g.digest) for g in mem.source.cells],
            s=mem.source.fingerprint,
            weights=mem.raw.tolist(),
        )
        group = variants(mem, table)
    items = {}
    for part in PANELS:
        series = []
        for q in queries(i, part):
            k = q["prompt"]
            results = {
                m: issue(agent, m, group, cache[k, name, source])
                for m, (name, how, source, keys) in CONDITIONS.items()
            }
            series.append(dict(prompt=k, outputs=results))
        items[part] = series
    return dict(id=item["id"], png=item["png"], page=d, seconds=cost, responses=items, kind=obs.kind)


@torch.inference_mode()
def freeze(pin):
    start, cpu = time.perf_counter(), time.process_time()
    if not __debug__ or any(p.exists() for p in (FREEZE, LOG, PIXELS, ASK)):
        raise FileExistsError("Earlier release")
    binds = verify(pin)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    agent, _ = Model.load(CONFIG, expected=PREVIEW, books=True, with_shelf=False)
    unique = set()
    try:
        heads = restore(agent)
        with np.load(MAP, allow_pickle=False) as ar:
            table = torch.tensor(ar["means"])
        cache = signals(agent, heads)
        print("Question views", len(cache), round(time.perf_counter() - start, 1))
        with gzip.open(LOG, "xt", encoding="utf8", compresslevel=2) as ledger, zipfile.ZipFile(
            PIXELS, "x"
        ) as bank:
            for i, item in enumerate(selected(NEW)):
                data = collect(agent, item, i, heads, cache, table, bank, unique)
                ledger.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
                if (i + 1) % 4 == 0:
                    print("Pages", i + 1, round(time.perf_counter() - start, 1))
    finally:
        agent.close()
    assert binds == verify(pin)
    write(
        FREEZE,
        dict(
            fit=pin,
            bindings=binds,
            cost=expense(start, cpu),
            pictures=len(unique),
            n=64,
            panels=PANELS,
            conditions=CONDITIONS,
            files={f.name: sha(f) for f in (LOG, PIXELS, ASK)},
        ),
    )
    print("Sealed", sha(FREEZE))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit")
    freeze(p.parse_args().fit)
