"""Reproducible standalone calls, without the validation key or prediction reuse."""

from __future__ import annotations

import os
from zipfile import ZipInfo

import torch

from equisymbol.visual_dialogue import foveal as model, ink
from research.reading_field import study as d, emit as base, train
from research.reading_field.study import c, model as f
from research.visual_dialogue import responses

from .survey import HERE, OUT

LOCATION = d.STORE / "optimal-view"
FILES = ("records.jsonl.gz", "pictures.zip")


def binding():
    return d.bind() | c.pins(
        [
            *(
                HERE / (k + ".py")
                for k in ("__init__", "survey", "bench", "preview", "emit")
            ),
            "equisymbol/optimal_view.py",
            d.M / "foveal.py",
            "research/formal/ViewBudget.lean",
            *(
                OUT / k
                for k in ("survey.json", "allocation.md", "protocol.md", "proof.json")
            ),
        ]
    )


def trained(pin):
    fit = d.read("fit-8b", pin)
    d.original(fit["data"])
    if not d.bind().items() <= fit["bindings"].items():
        raise ValueError("Original reader has changed")
    return fit


def table(fit, device):
    return f.parameters(c.check(train.filename("8b"), fit["tables"]), "8b", device)[
        "field"
    ]


def start(name, gpu=False):
    t = c.start()
    if name not in ("preview", "emit", "verified", "result"):
        raise ValueError("Unknown stage")
    if (OUT / (name + ".json")).exists():
        raise FileExistsError(name)
    if int(c.cost(t)["memory.max"]) > ((20 if gpu else 8) << 30):
        raise ValueError("Memory ceiling")
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise ValueError("CPU stage")
    return t


def check(name, pin):
    r = c.read(OUT / (name + ".json"), pin)
    assert r["stage"] == name
    c.verify(r["bindings"])
    return r


def publish(name, t, r, bound, *extras):
    c.verify(bound)
    record = dict(stage=name, bindings=bound | c.pins(extras), cost=c.cost(t), **r)
    print(
        name,
        c.save(OUT / (name + ".json"), record),
        round(record["cost"]["wall_s"], 3),
        flush=True,
    )


def order(i, modes):
    k = i % len(modes)
    return tuple(modes[k:]) + tuple(modes[:k])


def sample(gaze, page, archive, known):
    if gaze is None:
        return None
    field = gaze.probability
    tensor = gaze.observations.detach().cpu().contiguous().numpy()
    box, mass = f.window(field, page.size)
    entry = gaze.glyph
    key = c.digest(entry.payload)
    if key not in known:
        archive.writestr(ZipInfo(key + ".eqg"), entry.payload)
        known.add(key)
    return dict(
        **gaze.view,
        packet=key,
        unidentified=bool(entry.unidentified),
        pixels=ink.visual_hash(gaze.crop),
        probability=field.tolist(),
        fixed_box=box,
        fixed_mass=mass,
        observed=c.digest(tensor.tobytes()),
    )


def check_fixed(row, record):
    if record is None:
        raise ValueError("No second view")
    fixed = row["arms"]["field"]["region"]
    if (
        record["observed"] != row["rows"]["digest"]
        or list(record["fixed_box"]) != fixed["box"]
        or record["fixed_mass"] != fixed["mass"]
        or record["probability"] != fixed["probability"]
    ):
        raise ValueError(
            "The fixed and variable readers must share identical observations and field"
        )


def reset(peaks):
    for key, fun in (
        ("allocated_peak", torch.cuda.max_memory_allocated),
        ("reserved_peak", torch.cuda.max_memory_reserved),
    ):
        peaks[key] = max(peaks.get(key, 0), fun())
    torch.cuda.reset_peak_memory_stats()


def call(net, proc, field, page, question, mode, archive, known, peaks):
    reset(peaks)
    t = d.NOW()
    req, gaze = model.prepare(net, proc, page, question, mode, field)
    ready = d.NOW()
    prefix = f.prefill(net, req)
    first = d.NOW()
    answer = f.answer(net, prefix)
    last = d.NOW()
    occupied = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    key = base.checksum(req)
    source = sample(gaze, page, archive, known)
    result = responses.archive(archive, known, answer) | dict(limit=f.CAP)
    return dict(
        output=result,
        region=source,
        request=key,
        prefix=len(req.ids),
        grid=[f.shape(x) for x in req.planes],
        prepare_s=ready - t,
        forward_s=first - ready,
        write_s=last - first,
        busy_s=last - t,
        save_s=d.NOW() - last,
        allocated_peak=occupied,
        reserved_peak=reserved,
    )


def final_peaks(meta, peaks):
    for k, v in peaks.items():
        meta[k] = max(meta[k], v)
