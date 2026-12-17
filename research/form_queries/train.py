"""Single-device optimizer for the camera, common strip encoder and transitions."""

from __future__ import annotations
from copy import deepcopy
from time import perf_counter
import sys
import math

import numpy as np
from safetensors.torch import save_file, load_file
import torch

from equisymbol import form_queries as q, form_reader as reader
from research.glyph_law.inputs import bounds
from research.question_change import paths as check
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from . import course as c, camera, spelling, links

PROTOCOLS = {"detector": camera, "words": spelling, "links": links}
OUT = c.d.HERE
DIR = c.d.PRIVATE / "model"
RELEASE = OUT / "release.json"
MAPS = c.HOME / "proposals.safetensors"
MANIFEST = DIR / "manifest.json"


def model_path(name):
    return DIR / (name + ".safetensors")


def log(name):
    return OUT / (name + ".json")


def parameters(module):
    return sum(p.numel() for p in module.parameters())


def binding(pin):
    training = c.saved(pin)
    return dict(
        inputs=pin,
        registration=training["bindings"],
        software=c.digest(
            (
                "research/form_queries/train.py",
                "research/form_queries/spelling.py",
                "research/form_queries/camera.py",
                "research/form_queries/links.py",
                "equisymbol/form_reader.py",
                "research/stream_runtime.py",
                "research/train_stream_corpus.py",
                "research/visual_support/train.py",
            )
        ),
    )


def target(tag):
    return {"detector": q.Detector, "words": q.Words, "links": q.Links}[tag]()


def validate(tag, pin, lock):
    document = check.read(log(tag), pin)
    cfg = PROTOCOLS[tag]
    assert document["bindings"] == lock and document["tag"] == tag and document["steps"] == cfg.STEPS
    assert document["batch"] == cfg.BATCH and document["seed"] == cfg.SEED
    check.check(model_path(tag), document["weights"])
    return document


def restore(tag, pin, lock, device):
    doc = validate(tag, pin, lock)
    module = target(tag)
    module.load_state_dict(load_file(str(model_path(tag))), strict=True)
    assert parameters(module) == doc["parameters"]
    return module.requires_grad_(False).eval().to(device)


def feature_file(pin, lock):
    block = check.read(log("proposals"), pin)
    assert block["bindings"] == lock
    for k in ("detector", "words"):
        validate(k, block[k], lock)
    check.check(MAPS, block["contents"])
    return block


def batches(cfg, dev, special=None):
    with np.load(c.ARRAYS, allow_pickle=False) as raw:
        arrays = {k: torch.from_numpy(raw[k]).to(dev) for k in raw.files}
    if cfg == links:
        assert special
        first = load_file(str(MAPS), device=str(dev))
    else:
        assert not special
        path = c.PAGES if cfg == camera else c.STRIPS
        first = torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False)).to(dev)
    return cfg.Batches(first, arrays)


def rate(cfg, i):
    warm = math.ceil(0.05 * cfg.STEPS)
    if i <= warm:
        return cfg.RATE * i / warm
    return cfg.RATE * (0.05 + 0.475 * (1 + math.cos(math.pi * (i - warm) / (cfg.STEPS - warm))))


def track(model, course, cfg):
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.01, lr=cfg.RATE, fused=True)
    average = deepcopy(model).eval().requires_grad_(False)
    updated = list(average.parameters())
    base = list(model.parameters())
    logbook = []
    start = perf_counter()
    for i in range(1, cfg.STEPS + 1):
        opt.zero_grad(set_to_none=True)
        score, values = course.objective(model)
        score.backward()
        norm = torch.nn.utils.clip_grad_norm_(base, 5.0, foreach=True)
        opt.param_groups[0]["lr"] = rate(cfg, i)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(updated, base, max(0.005, 1.0 / i))
            row = torch.cat([score.reshape(1), norm.reshape(1), values]).detach().double()
            if (i - 1) % 128 == 0:
                accum = torch.zeros_like(row)
                high = torch.zeros_like(norm)
            accum += row
            high = torch.maximum(high, norm)
            if i % 128 == 0:
                if not bool(torch.isfinite(accum).all()):
                    raise FloatingPointError("Nonfinite fit")
                stage = (accum / 128.0).tolist()
                elapsed = perf_counter() - start
                logbook.append(
                    dict(
                        step=i,
                        seconds=elapsed,
                        mean=stage[0],
                        terms=stage[2:],
                        norm=stage[1],
                        peak=float(high),
                        lr=rate(cfg, i),
                    )
                )
                if i % 512 == 0 or i == 128:
                    print(i, round(elapsed, 3), round(stage[0], 4), round(float(high), 3), flush=True)
    assert logbook[-1]["step"] == cfg.STEPS
    with torch.no_grad():
        for dst, src in zip(average.buffers(), model.buffers(), strict=True):
            dst.copy_(src)
    return average, logbook


def main(tag, pin, special=None):
    start = perf_counter()
    root = bounds(20, True)
    lock = binding(pin)
    cfg = PROTOCOLS[tag]
    DIR.mkdir(exist_ok=True, parents=True)
    if log(tag).exists() or model_path(tag).exists():
        raise FileExistsError("Preserve terminal checkpoint")
    if tag == "links":
        feature_file(special, lock)
    else:
        assert special is None
    with job(0.75) as worker:
        first = energy(worker.gpus)
        torch.manual_seed(cfg.SEED)
        training = batches(cfg, worker.device, special)
        model = target(tag).to(worker.device)
        avg, history = track(model, training, cfg)
        state = {k: t.detach().cpu().contiguous() for k, t in avg.state_dict().items()}
        step = model_path(tag).with_suffix(".stage")
        assert all(torch.isfinite(x).all() for x in state.values())
        save_file(state, str(step))
        check_model = target(tag)
        check_model.load_state_dict(load_file(str(step)), strict=True)
        assert all(torch.equal(v, state[k]) for k, v in check_model.state_dict().items())
        cost = measured(root, start, worker, first)
        assert cost["allocated"] < 19 * 2**30 and cost["seconds"] <= 5400
        step.rename(model_path(tag))
        check.save(
            log(tag),
            dict(
                bindings=lock,
                tag=tag,
                seed=cfg.SEED,
                proposals=special,
                history=history,
                parameters=parameters(model),
                weights=c.d.sha(model_path(tag)),
                batch=cfg.BATCH,
                steps=cfg.STEPS,
                examples=cfg.BATCH * cfg.STEPS,
                cost=cost,
            ),
        )
        print(tag, c.d.sha(log(tag)), flush=True)


def release(course, a, b, features, edge):
    start = perf_counter()
    root = bounds(8, False)
    lock = binding(course)
    spec = dict(detector=a, words=b, links=edge)
    doc = feature_file(features, lock)
    assert doc["detector"] == a and doc["words"] == b
    reports = {k: validate(k, v, lock) for k, v in spec.items()}
    assert reports["links"]["proposals"] == features
    hashes = {k: v["weights"] for k, v in reports.items()}
    check.save(MANIFEST, dict(schema="form-reader-v1", modules=hashes))
    restored = reader.Reader.load(MANIFEST, c.d.sha(MANIFEST))
    counts = restored.network.inventory()
    assert counts["total"] == sum(x["parameters"] for x in reports.values()) <= 2_000_000
    from research.emit_stream_inline import receipt

    cost = receipt(root, start)
    check.save(
        RELEASE,
        dict(
            bindings=lock,
            training=spec,
            features=features,
            modules=hashes,
            parameters=counts,
            bytes=MANIFEST.stat().st_size + sum(model_path(k).stat().st_size for k in hashes),
            manifest=c.d.sha(MANIFEST),
            cost=cost,
        ),
    )
    print(c.d.sha(RELEASE))


def verify(pin):
    doc = check.read(RELEASE, pin)
    lock = binding(doc["bindings"]["inputs"])
    assert lock == doc["bindings"]
    check.check(MANIFEST, doc["manifest"])
    for k, v in doc["training"].items():
        assert validate(k, v, lock)["weights"] == doc["modules"][k]
    return doc


if __name__ == "__main__":
    if sys.argv[1] == "release":
        release(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
