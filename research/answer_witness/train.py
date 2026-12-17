"""One training-only rehearsal, then three balanced, strictly final-step fits."""

from __future__ import annotations
from hashlib import sha256
import gc
import math
import os
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from equisymbol.answer_witness import Witness, criterion
from equisymbol.phrase_reader import INTERVAL
from research.stream_legend import read, sha
from research.visual_support import read as data, train as original
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.glyph_law.inputs import bounds
from . import course as c

DEVELOP = c.OUT / "trial.json"
TRAIN = c.OUT / "fit.json"
CAL = c.HOME / "calibration.npz"
ARMS = ("broad", "unseen", "paired")
COST = original.COST
STEPS = 4 * 2048
SEED = c.SEED
PEAK = 0.0004


def signature(model):
    key = sha256()
    for name, x in sorted(model.state_dict().items()):
        key.update(repr((name, tuple(x.shape), str(x.dtype))).encode())
        key.update(x.detach().cpu().contiguous().numpy().tobytes())
    return key.hexdigest()


def bindings(pin):
    c.pin(c.SUMMARY, pin)
    return dict(
        course=pin,
        prior=c.PAST,
        implementation=original.bindings(c.COURSE),
        code=c.codes(
            c.HERE / "train.py",
            c.HERE / "course.py",
            "equisymbol/visual_roles.py",
            "equisymbol/answer_witness.py",
            "research/visual_support/read.py",
            "research/visual_support/train.py",
        ),
        updates=STEPS,
        seed=SEED,
        lr=PEAK,
    )


def measured(*args):
    h = original.measured(*args)
    assert h["allocated"] <= 19 * 2**30
    return h


def fresh(device):
    torch.manual_seed(SEED)
    model = Witness().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK, weight_decay=0.01, fused=device.type == "cuda")
    n = sum(p.numel() for p in model.parameters())
    assert n + COST <= original.BUDGET
    return model, opt, dict(trainable=n, total=n + COST, frozen=COST, initial=signature(model))


def rate(step):
    assert 1 <= step <= STEPS
    j = math.ceil(0.05 * STEPS)
    if step <= j:
        return PEAK * step / j
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * (step - j) / (STEPS - j)))


def pack(lesson, rows):
    """Use the identical field builder for fitting and validation, with dynamic padding."""
    selected = rows[..., :2].reshape(-1, 32).astype("i8")
    pad = lesson.words != 1
    i = torch.arange(1, pad.shape[1] + 1, device=lesson.device)
    widths = (pad * i).amax(1).cpu().numpy()
    assert (widths >= 2).all()
    lengths = lesson.queries["p"] + lesson.queries["q"]
    truth = (lesson.gold >= 0).cpu().numpy()
    assert truth[selected[:, 0::2]].all() and not truth[selected[:, 1::2]].any()
    sizes = lengths[selected].max(1)
    words = widths[selected].max(1)
    lesson.plan = [(x, int(n), int(m)) for x, n, m in zip(selected, sizes, words, strict=True)]
    assert len(lesson.plan) == STEPS and min(sizes) > 0 and max(sizes) <= 960
    return torch.as_tensor(rows[..., 2].reshape(-1, 16), dtype=torch.bool, device=lesson.device)


def absolute_site(batch, example, ids):
    return example.sites[ids] + batch.sizes[:, 0] * INTERVAL


def step(reader, head, opt, lesson, examples, flags, i, *, paired):
    ids, batch = lesson.batch(i)
    proposal = absolute_site(batch, examples, ids)
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = rate(i + 1)
    logits = head(reader, batch, proposal, examples.concentration[ids])
    loss = criterion(logits, flags[i], paired)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    hit = ((logits[::2] > 0).float().mean() + (logits[1::2] < 0).float().mean()) / 2
    return torch.stack((loss.detach(), norm, hit))


@torch.no_grad()
def predict(reader, head, lesson, examples):
    result = torch.full((lesson.n,), float("nan"), device=lesson.device)
    for i in range(len(lesson.plan)):
        ids, batch = lesson.batch(i)
        proposal = absolute_site(batch, examples, ids)
        result[ids] = head(reader, batch, proposal, examples.concentration[ids])
    assert result.isfinite().all()
    return result


def statepath(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return c.HOME / (arm + ".safetensors")


def restore(arm, pin, device):
    path = statepath(arm)
    c.pin(path, pin)
    model = Witness()
    model.load_state_dict(load_file(str(path)), strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval().requires_grad_(False).to(device)


def trial(reader, lesson, proposed, plans):
    seen = []
    verify = signature(reader)
    out = []
    for name in ARMS:
        net, opt, init = fresh(lesson.device)
        seen.append(init["initial"])
        flags = pack(lesson, plans["broad" if name == "broad" else "unseen"])
        tests = {
            0,
            1,
            max(range(STEPS), key=lambda j: lesson.plan[j][1]),
            max(range(STEPS), key=lambda j: lesson.plan[j][2]),
        }
        if name == "paired":
            tests.add(int(flags.sum(1).argmax()))
        probes = []
        for i in sorted(tests):
            m = step(reader, net, opt, lesson, proposed, flags, i, paired=name == "paired")
            assert m.isfinite().all() and m[1] > 0
            assert all(p.grad is None for p in reader.parameters()) and all(
                p.grad is not None for p in net.parameters()
            )
            probes.append(
                dict(
                    batch=i,
                    sites=lesson.plan[i][1],
                    words=lesson.plan[i][2],
                    values=m.tolist(),
                    pairs=int(flags[i].sum()),
                )
            )
        assert signature(net) != seen[-1] and signature(reader) == verify
        out.append(dict(arm=name, checks=probes, **init))
        del net, opt
    assert len(set(seen)) == 1
    return dict(admitted=True, reset=len(out), tests=out, original=verify)


def fit(reader, lesson, proposed, plans, small, dev, rehearsal):
    scores = dict(confidence=dev.concentration)
    assert (
        original.calibrate_head(dev.concentration, dev) == read(original.TRAIN)["cutoffs"]["confidence"]
    )
    summary = {}
    for arm in ARMS:
        t = perf_counter()
        schedule = "broad" if arm == "broad" else "unseen"
        flags = pack(lesson, plans[schedule])
        net, opt, spec = fresh(lesson.device)
        assert spec["initial"] == rehearsal["tests"][0]["initial"]
        records = []
        net.train()
        values = []
        for i in range(STEPS):
            values.append(step(reader, net, opt, lesson, proposed, flags, i, paired=arm == "paired"))
            if (i + 1) % 512 == 0:
                v = torch.stack(values)
                avg = v.mean(0).tolist()
                assert v.isfinite().all()
                records.append(
                    dict(
                        update=i + 1,
                        rate=rate(i + 1),
                        clipped=int((v[:, 1] > 1).sum()),
                        loss=avg[0],
                        norm=avg[1],
                        hit=avg[2],
                    )
                )
                print(arm, i + 1, round(avg[0], 5), round(perf_counter() - t, 3), flush=True)
                values = []
        assert len(records) == 16 and signature(reader) == rehearsal["original"]
        past = statepath(arm)
        assert not past.exists()
        save_file(net.state_dict(), str(past))
        frozen = restore(arm, sha(past), lesson.device)
        assert signature(net) == signature(frozen) != spec["initial"]
        scores[arm] = predict(reader, frozen, small, dev)
        summary[arm] = dict(
            weights=sha(past),
            bytes=past.stat().st_size,
            trajectory=records,
            schedule=schedule,
            seconds=perf_counter() - t,
            **spec,
        )
        del net, opt, frozen
        gc.collect()
    rules = {k: original.calibrate_head(s, dev) for k, s in scores.items()}
    with CAL.open("xb") as f:
        np.savez(
            f,
            truth=dev.y.cpu().numpy(),
            site=dev.sites.cpu().numpy(),
            language=dev.language.cpu().numpy(),
            **{k: s.cpu().numpy() for k, s in scores.items()},
        )
    return dict(systems=summary, cutoffs=rules, calibration=sha(CAL))


def authenticated(pin):
    c.pin(TRAIN, pin)
    x = read(TRAIN)
    assert x["bindings"] == bindings(x["bindings"]["course"])
    c.pin(DEVELOP, x["trial"])
    c.pin(c.BASE, c.BOUND)
    c.pin(CAL, x["calibration"])
    for arm in ARMS:
        c.pin(statepath(arm), x["systems"][arm]["weights"])
    return x


def main(stage, key):
    start = perf_counter()
    root = bounds(20, True)
    if stage == "trial":
        out, pin = DEVELOP, key
        assert not DEVELOP.exists()
    elif stage == "fit":
        c.pin(DEVELOP, key)
        history = read(DEVELOP)
        pin = history["bindings"]["course"]
        out = TRAIN
        assert history["admitted"] and history["bindings"] == bindings(pin)
    else:
        raise ValueError(stage)
    assert not any(p.exists() for p in (TRAIN, CAL, *[statepath(k) for k in ARMS]))
    plans = c.authenticated(pin)
    projection = c.old.dataset(c.COURSE)
    b = bindings(pin)
    with job(0.8) as group:
        before = energy(group.gpus)
        reader, lex = data.restore(group.device)
        lesson = data.Course("train", projection, lex, group.device)
        proposed = data.extract(reader, lesson)
        keyproof = sha256(
            proposed.sites.cpu().numpy().tobytes() + proposed.concentration.cpu().numpy().tobytes()
        ).hexdigest()
        if stage == "trial":
            report = trial(reader, lesson, proposed, plans)
        else:
            small = data.Course("calibration", projection, lex, group.device)
            dev = data.extract(reader, small)
            assert len(dev.y) == 658
            report = fit(reader, lesson, proposed, plans, small, dev, history)
            report.update(trial=key, trial_proposal_bytes_equal=history["proposals"] == keyproof)
        report.update(
            bindings=b, proposals=keyproof, examples=lesson.n, cost=measured(root, start, group, before)
        )
    c.paths.save(out, report)
    print("terminal", stage, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
