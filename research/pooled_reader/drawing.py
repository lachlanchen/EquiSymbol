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


OUTPUT = train.PUBLIC / "drawing.json"
DEST = train.PRIVATE / "drawing"
CODE = [
    "research/pooled_reader/drawing.py",
    "research/replay_stream_page_ink.py",
    "radial/stream_picture_check.py",
    "radial/stream_scalar.py",
    "equisymbol/pooled_reader.py",
]
SPLIT = prior.MASK
ADDRESSES = ("valid", "target", "supported", "position", "collection")
FIELDS = ("hidden", "visible")


def windows(run):
    assert sha(prior.RECEIPT) == train.io.plan.IMAGES and sha(prior.train.SCHEDULE) == prior.BIND
    info = train.io.plan.data.authenticated(train.io.plan.SOURCE)
    indices, dev = train.draw.validation(info)
    assert dev == read(prior.train.SCHEDULE)["dev"]
    data = train.images.Pages(train.lexicon()[0], "dev")
    assert data.source.binary == info["dev"]["binary"]
    return prior.train.bench_keys(data, indices, run)


def original():
    record = read(prior.RECEIPT)
    path = prior.STORE / "decisions.npz"
    assert sha(path) == record["private"]["decisions.npz"]
    with np.load(path, allow_pickle=False) as raw:
        base = {
            k: raw[k]
            for k in (
                *ADDRESSES,
                "network",
                "restored",
                "nearest",
                "ink_mse",
                "clean",
                "ties",
                "distance",
            )
        }
    assert base["valid"].shape == (771, 168)
    assert np.array_equal(base["network"], base["restored"])
    measured = summarize(base, np.ones_like(base["valid"], dtype=bool))
    for tag, key, hits in (("hidden", "masked", "exact"), ("visible", "visible", "visible_exact")):
        overall = record["assessment"]["overall"]
        assert measured[tag]["n"] == overall[key]
        assert measured[tag]["correct"] == overall[hits]
        measured[tag]["bits"] = overall[hits.replace("exact", "bits") + "_mean"]
    return base, measured


def images(net, task, raw, local, keys, bank, device):
    assert not net.training and not task.inputs[task.roles != prior.GLYPH].any()
    target = torch.as_tensor(raw.astype(np.int64), device=device).gather(1, task.sites)
    valid = task.valid
    assert torch.equal(target < prior.core.EDGE, valid)
    assert torch.equal(target[valid], prior.ordinal(task.targets)[valid].long())
    pixels = task.inputs[..., 128:]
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


def summarize(data, restrict):
    result = {}
    target = data["target"]
    hidden = np.arange(target.shape[1])[None, :] < SPLIT
    valid = data["valid"] & restrict
    for label, mask in zip(FIELDS, (valid & hidden, valid & ~hidden), strict=True):
        n = int(mask.sum())
        if not n:
            result[label] = dict(n=n)
            continue
        hits = {k: data[k][mask] == target[mask] for k in ("network", "nearest", "clean")}
        result[label] = dict(
            n=n,
            covered=int(data["supported"][mask].sum()),
            correct=int(hits["network"].sum()),
            accuracy=float(hits["network"].mean()),
            mse=float(data["ink_mse"][mask].mean(dtype=np.float64)),
            clean=int(hits["clean"].sum()),
            nearest=int(hits["nearest"].sum()),
            both=int((hits["network"] & hits["nearest"]).sum()),
            ties=int((data["ties"][mask] > 1).sum()),
            same_as_nearest=int((data["network"][mask] == data["nearest"][mask]).sum()),
            exact_match_in_gallery=int((data["distance"][mask] == 0).sum()),
        )
        if "bits" in data:
            result[label]["bits"] = float(data["bits"][mask].mean(dtype=np.float64))
    return result


def comparisons(data, ref):
    assert all(np.array_equal(data[k], ref[k]) for k in ADDRESSES)
    result = {}
    truth = data["target"]
    hit = data["network"] == truth
    control = ref["network"] == truth
    hidden = np.arange(truth.shape[1])[None, :] < SPLIT
    for label, mask in zip(FIELDS, (data["valid"] & hidden, data["valid"] & ~hidden), strict=True):
        gain = int((mask & hit & ~control).sum())
        loss = int((mask & ~hit & control).sum())
        n = int(mask.sum())
        assert n > 0
        result[label] = dict(
            n=n, gains=gain, losses=loss, delta=(gain - loss) / n, retained=(gain - loss) * 100 >= -3 * n
        )
    return result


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
