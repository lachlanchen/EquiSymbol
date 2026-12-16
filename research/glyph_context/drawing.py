"""Return actual PNGs at the original 129,528 probe sites, then read from bytes."""

from __future__ import annotations

import math
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

from research import replay_stream_page_ink as prior
from research.stream_legend import read, write, sha

from . import train
from research.pooled_reader.drawing import windows, original, summarize, comparisons


OUTPUT = train.PUBLIC / "drawing.json"
DEST = train.PRIVATE / "drawing"
CODE = [
    "research/pooled_reader/drawing.py",
    "research/glyph_context/drawing.py",
    "research/replay_stream_page_ink.py",
    "radial/stream_picture_check.py",
    "radial/stream_scalar.py",
    "equisymbol/context_reader.py",
]
SPLIT = prior.MASK
ADDRESSES = ("valid", "target", "supported", "position", "collection")
FIELDS = ("hidden", "visible")


def images(net, task, raw, local, keys, bank, device):
    assert not net.training and not task.inputs[task.roles != prior.GLYPH].any()
    target = torch.as_tensor(raw.astype(np.int64), device=device).gather(1, task.sites)
    valid = task.valid
    assert torch.equal(target < prior.core.EDGE, valid)
    assert torch.equal(target[valid], prior.ordinal(task.targets)[valid].long())
    pixels = task.inputs
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        ink, logits = net.restore(pixels, task.roles, task.sites)
    # Independently replay the drawing after the only observable object (PNG)
    # has left the network. No hidden states go to either recognizer.
    output = prior.as_bytes(ink)
    assert torch.equal(output.float() / 255, ink)
    local.write_bytes(prior.pack(output))
    decoded = prior.unpack(local.read_bytes()).to(device)
    assert torch.equal(output, decoded)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        actual = net.name(decoded.float() / 255)
        clean = net.name(task.ink)
        bits, hits = prior.core.digit_loss(actual, task.targets)
    assert torch.equal(actual, logits)
    predicted, lp = prior.modes(actual)
    recovered = prior.ordinal(predicted)
    assert torch.equal(hits[valid], (recovered == target)[valid])
    lookup = bank.nearest(decoded.flatten(0, 1))
    values = dict(
        valid=valid,
        target=target.int(),
        supported=task.supported,
        position=task.sites.short(),
        network=recovered,
        logp=lp,
        clean=prior.ordinal(prior.modes(clean)[0]),
        bits=bits / math.log(2),
        ink_mse=(decoded.float() / 255 - task.ink).square().mean(-1),
        **prior.gallery_bits(lookup, keys, valid.shape),
    )
    for x in values.values():
        assert x.shape == valid.shape and torch.isfinite(x).all()
    return {k: v.cpu().numpy() for k, v in values.items()}


def replay(net, bench, views, keys, bank, folder, device, base, pretrain):
    start = perf_counter()
    folder.mkdir()
    parts = []
    for j, (i, values, seed) in enumerate(bench):
        task = train.images.fetch(views, values, seed)
        records = images(net, task, values, folder / f"returned-{j:04}.png", keys, bank, device)
        records["collection"] = np.full(len(values), i, np.int16)
        parts.append(records)
    records = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    records_file = folder / "decisions.npz"
    np.savez(records_file, **records)
    assert len(records["valid"]) == 771
    with np.load(records_file, allow_pickle=False) as archive:
        for k in records:
            assert np.array_equal(records[k], archive[k])
    groups = prior.source.GROUPS
    assert len(groups) == 13
    by_group = {
        g: summarize(records, (records["collection"] == j)[:, None]) for j, g in enumerate(groups)
    }
    metrics = summarize(records, True)
    assert all(sum(a[k]["n"] for a in by_group.values()) == metrics[k]["n"] for k in FIELDS)
    result = dict(
        scores=metrics,
        groups=by_group,
        reference=comparisons(records, base),
        ideographs=summarize(records, prior.cjk(records["target"])),
        files={f.name: sha(f) for f in sorted(folder.iterdir())},
        seconds=perf_counter() - start,
    )
    if pretrain is not None:
        result["pretrain"] = comparisons(records, pretrain)
        result["retained"] = all(a["retained"] for a in result["pretrain"].values())
    return records, result


@torch.inference_mode()
def run(trial, *pins):
    start = perf_counter()
    train.bounds(20, True)
    if OUTPUT.exists() or DEST.exists():
        raise FileExistsError("Keep the terminal restoration comparison")
    M = train.task.PRESET
    fits = dict(zip(M, pins, strict=True))
    assert sha(train.TRIAL) == trial
    schedule = read(train.TRIAL)["bindings"]
    # Replaying the immutable course signature includes a CPU gradient fixture.
    with torch.inference_mode(False), torch.enable_grad():
        assert schedule == train.signature(schedule["teacher"])
    with train.job(0.78) as worker, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert worker.world == 1
        begin = train.energy(worker.gpus)
        device = worker.device
        bench = windows(worker)
        views = train.images.Images.load(device)
        base, reference = original()
        keys, bank, statistics = prior.palette(views)
        assert statistics == read(prior.RECEIPT)["observer"]
        measures = {}
        first = None
        for arm, pin in fits.items():
            net = train.restore(arm, pin, trial, device).layer
            if arm != train.task.DRAW:
                assert read(train.paths(arm)[0])["job"]["parent"] == fits[train.task.DRAW]
            records, item = replay(net, bench, views, keys, bank, Path(tmp) / arm, device, base, first)
            measures[arm] = item
            if arm == train.task.DRAW:
                first = records
            print(arm, item["scores"], flush=True)
        final = dict(
            trial=trial,
            fits=fits,
            baseline=train.io.plan.IMAGES,
            reference=reference,
            code={k: sha(k) for k in CODE},
            methods=measures,
            observer=statistics,
            cost=train.original.guard(start),
            begin=begin,
            end=train.energy(worker.gpus),
        )
        Path(tmp).rename(DEST)
        write(OUTPUT, final)
        print("drawing", sha(OUTPUT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
