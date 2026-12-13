"""Matched continuation on actual text runs. No official transfer labels are opened."""

from __future__ import annotations

from hashlib import sha256
from math import isfinite
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from radial.stream_crop_observation import CropLayer
from radial.stream_optical_words import OpticalReader, ROWS
from radial.stream_reading_layer import CENTRAL, HIDDEN
from research import train_stream_reading_layer as parent
from research import observe_stream_crop_learning as source
from research import stream_reading_batches as old
from research.stream_legend import sha, write, read

schedule = source.schedule
m = source.m
HERE = "research/train_stream_crop_learning.py"
ARMS = ("cuts", "tone")
SEED = schedule.SEED
PADDING = -100


def artifacts(arm):
    if arm not in ARMS:
        raise ValueError("Expected arm cuts or tone")
    return m.PUBLIC / (arm + "-fit.json"), m.STORE / (arm + ".safetensors")


def pins():
    return parent.dependencies() | {
        name: sha(name)
        for name in [
            HERE,
            source.HERE,
            schedule.HERE,
            "radial/stream_crop_observation.py",
            "radial/stream_optical_words.py",
        ]
    }


class Windows:
    def __init__(self, spec, values, targets):
        self.where = torch.tensor(spec, dtype=torch.int64, device=values.device)
        self.values, self.targets = values, targets
        self.index = torch.arange(schedule.WIDTH, device=values.device)[None]

    def __len__(self):
        return len(self.where)

    def choose(self, which):
        loc = self.where[torch.as_tensor(which, device=self.values.device)]
        mask = self.index < loc[:, 1, None]
        # A padded position cannot contribute a label, residual or attention key.
        index = loc[:, 0, None] + self.index * mask
        labels = self.targets[index].masked_fill(~mask, PADDING)
        x = self.values[index].float().masked_fill_(~mask[..., None], 0.0)
        return x, mask, labels


def features(spec, device):
    n = spec["totals"]["printed"]
    pixels = torch.empty((n, source.WIDTH), dtype=torch.float16, device=device)
    data = np.memmap(source.VECTORS, dtype="<f2", mode="r", shape=tuple(pixels.shape))
    for i in range(0, n, 65536):
        sub = slice(i, i + 65536)
        pixels[sub].copy_(torch.from_numpy(data[sub].copy()))
    target = torch.from_numpy(np.fromfile(m.FOLDER / "targets.u16", dtype="<u2").astype("i8")).to(device)
    rows = schedule.roster(spec)
    return tuple(Windows(schedule.windows(rows, k), pixels, target) for k in ("fit", "validation"))


def extend(x):
    # Old independent cells keep the original 384-vector. Missing side
    # observations give zero correction in this retention control.
    return F.pad(x, (0, m.EXTRA))


def mixed_loss(net, bank, new, previous, *, fast=True):
    x, valid, target = new
    pages, keep, single, gold, counts = previous
    labels = torch.cat((target.flatten(), gold))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        a = net.contextual(x, valid)
        b = net.contextual(extend(pages), keep)
        c = net.contextual(extend(single))
        learned = torch.cat([w.reshape(-1, HIDDEN) for w in (a, b, c)])
        optic = torch.cat([w[..., :CENTRAL].reshape(-1, CENTRAL) for w in (x, pages, single)])
        total, measures = parent.objective(net, learned, optic, bank, labels, fused=fast)
    return total, measures, counts


@torch.inference_mode()
def test_windows(net, dev, bank, space):
    totals = torch.zeros(7, dtype=torch.float64, device=bank.device)
    net.eval()
    for k in range(0, len(dev), 8):
        x, mask, labels = dev.choose(range(k, min(k + 8, len(dev))))
        o = net(x, bank, mask)
        chosen = o.argmax(dim=-1)
        losses = F.cross_entropy(
            o.flatten(0, 1), labels.flatten(), ignore_index=PADDING, reduction="sum"
        )
        correct = (chosen == labels) & mask
        summary = torch.stack(
            (
                mask.sum(),
                correct.sum(),
                losses,
                (correct | ~mask).all(1).sum(),
                (labels == space).sum(),
                (correct & (labels == space)).sum(),
                ((labels != space) & mask & (chosen == space)).sum(),
            )
        )
        totals += summary.double()
        del o
    n, hits, nll, pieces, spaces, gaps, extra = totals.tolist()
    return dict(
        windows=len(dev),
        positions=int(n),
        correct=int(hits),
        nats=nll / n,
        complete=int(pieces),
        spaces=int(spaces),
        spaces_correct=int(gaps),
        false_spaces=int(extra),
    )


def init(reader, arm, device):
    model = CropLayer(ROWS, arm == "tone")
    keys = model.load_state_dict(reader.layer.state_dict(), strict=False)
    assert keys.missing_keys == (["tone.weight"] if arm == "tone" else []) and not keys.unexpected_keys
    return model.to(device)


def fit(net, bank, train, planned, old_data, old_views, device, begin):
    restore = old.Sequence(device, fit=True, budget=3072)
    assert len(restore.plan) > planned["updates"]
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0004, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    trace = sha256()
    old_trace = sha256()
    net.train()
    progress = []
    totals = torch.zeros(7, dtype=torch.float64, device=device)
    audit = torch.zeros(4, device=device, dtype=torch.long)
    total = planned["updates"]
    epochs = 0
    used = 0
    exposure = 0
    t = perf_counter()
    for step, (period, subset) in enumerate(schedule.epochs(train), 1):
        schedule.trace(trace, period, subset)
        width, rows = restore.plan[step - 1]
        old.trace(old_trace, width, rows)
        repeated = restore.batch(width, rows, old_data, old_views)
        prepared = train.choose(subset)
        rate = old.rate(step, total) * 0.4
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        likelihood, measure, stamp = mixed_loss(net, bank, prepared, repeated)
        likelihood.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        audit += stamp
        totals[:4] += measure
        totals[4] = torch.maximum(totals[4], norm.double())
        totals[5] += prepared[1].sum()
        totals[6] += repeated[3].ne(PADDING).sum()
        if step in (1, 64, total) or step % 512 == 0:
            nats, aux, hits, n, peak, local, old_count = totals.tolist()
            assert (
                all(isfinite(k) for k in (nats, hits, n, peak, local, old_count))
                and n == local + old_count
                and aux == 0
            )
            used += int(local)
            exposure += int(old_count)
            delta = dict(
                step=step,
                epoch=period + 1,
                lr=rate,
                nll=nats / n,
                correct=int(hits),
                new=int(local),
                earlier=int(old_count),
                peak_gradient=peak,
                seconds=perf_counter() - begin,
            )
            progress.append(delta)
            print(
                "step",
                step,
                total,
                "accuracy",
                round(hits / n, 5),
                "seconds",
                round(delta["seconds"], 2),
                flush=True,
            )
            totals.zero_()
        epochs = period + 1
    assert trace.hexdigest() == planned["order"] and len(progress) > 0 and epochs == schedule.EPOCHS
    assert used == planned["supervised"]
    return dict(
        progress=progress,
        ordered=trace.hexdigest(),
        rehearsal=old_trace.hexdigest(),
        epochs=epochs,
        steps=step,
        new=used,
        old=exposure,
        signature=audit.tolist(),
        seconds=perf_counter() - t,
    )


def check(arm, pin, seen):
    path, model = artifacts(arm)
    if not pin or sha(path) != pin:
        raise ValueError("External weight receipt required")
    x = read(path)
    assert x["arm"] == arm and x["bindings"] == pins() and x["observations"] == seen
    assert sha(model) == x["weights"]
    return x


def main(arm, seen):
    begin = perf_counter()
    path, model = artifacts(arm)
    if path.exists() or model.exists():
        raise FileExistsError("Retain previous weights")
    info, prep, proof = source.validate(seen)
    old_meta = read(m.original.PUBLIC / "choice.json")
    parent.verify(old_meta["observations"])
    parent.verify_schedule(parent.SCHEDULE)
    sig = pins()
    source.numerical()
    with source.job(0.76) as run:
        dev = run.device
        before = source.energy(run.gpus)
        assert (
            run.world == 1 and "4090" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
        )
        torch.manual_seed(SEED)
        fixture = parent.probe(dev)
        reader = OpticalReader.load(m.PARENT, "field", device=dev)
        train, validation = features(prep, dev)
        obs, styles, keys, _ = parent.inputs("field", dev)
        assert torch.equal(reader.bank, keys)
        torch.manual_seed(SEED)
        net = init(reader, arm, dev)
        before_fit = {k: v.detach().cpu().clone() for k, v in net.named_parameters()}
        space = reader.alphabet.index(" ")
        baseline = test_windows(net, validation, keys, space)
        print("baseline", baseline, "start", arm, net.sizes(), flush=True)
        trained = fit(net, keys, train, proof["rule"], obs, styles, dev, begin)
        result = test_windows(net, validation, keys, space)
        state = net.deployed()
        change = {k: int(torch.count_nonzero(state[k] != v)) for k, v in before_fit.items()}
        assert sum(change.values()) > 0 and all(torch.isfinite(v).all() for v in state.values())
        stage = model.with_suffix(".partial")
        save_file(state, str(stage))
        restore = CropLayer(ROWS, arm == "tone")
        restore.load_state_dict(load_file(str(stage)), strict=True)
        assert all(torch.equal(v, state[k]) for k, v in restore.state_dict().items())
        assert sig == pins() and sha(source.CARD) == seen
        after = source.energy(run.gpus)
        cost = source.limits(run, begin)
        stage.rename(model)
    report = dict(
        arm=arm,
        bindings=sig,
        parent=m.PARENT,
        seed=SEED,
        observations=seen,
        crops=info["training"],
        verification=info["verification"],
        transfer=info["pages"],
        steps=trained,
        parameters=net.sizes(),
        change=change,
        fixture=fixture,
        initial=baseline,
        final=result,
        before=before,
        after=after,
        weights=sha(model),
        resources=cost,
    )
    write(path, report)
    print(sha(path), result, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
