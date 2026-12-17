"""Estimate support for the frozen reader. No evaluation page enters fitting."""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from equisymbol.visual_support import Support, observe
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.stream_legend import read, sha
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.visual_evidence import calibrate
from . import course as c, read as data


SEED = 20261231
CUTOFF = Fraction(95, 100)
ARMS = ("context", "scalar")
DEVELOP = c.OUT / "trial.json"
TRAIN = c.OUT / "fit.json"
COST = 20519132
BUDGET = 21275320


def bindings(pin):
    return dict(
        course=pin,
        reader=c.BOUND,
        seed=SEED,
        code=c.codes(
            c.HERE / "read.py",
            c.HERE / "train.py",
            c.HERE / "course.py",
            "research/visual_evidence/calibrate.py",
            "research/reading_transfer/batches.py",
            *(
                Path("equisymbol") / (name + ".py")
                for name in (
                    "visual_support",
                    "phrase_reader",
                    "phrase_system",
                    "phrase_runs",
                    "phrase_execution",
                )
            ),
            "radial/stream_image_pointer.py",
            "research/stream_runtime.py",
        ),
    )


def measured(root, start, worker, begin):
    torch.cuda.synchronize()
    end = energy(worker.gpus)
    d = receipt(root, start)
    d.update(
        gpu=worker.usage(),
        before=begin,
        after=end,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    if "boards" in begin and "boards" in end:
        a, b = begin["boards"][0], end["boards"][0]
        assert a["uuid"] == b["uuid"] and b["millijoules"] >= a["millijoules"]
        d["board_joules"] = (b["millijoules"] - a["millijoules"]) / 1000
    assert (
        worker.world == 1
        and d["swap_bytes"] == 0
        and d["allocated"] <= 20 * 2**30
        and d["seconds"] <= 5400
    )
    return d


def fresh(arm, sample):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(SEED)
    head = Support(scalar=arm == "scalar").to(sample.device)
    head.normalize(sample)
    params = sum(p.numel() for p in head.parameters())
    buffers = sum(p.numel() for p in head.buffers())
    values = params + buffers + COST
    assert values <= BUDGET
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    return head, opt, dict(trainable=params, statistics=buffers, frozen=COST, total=values)


def step(head, opt, x, y, weight):
    opt.zero_grad(set_to_none=True)
    out = head(x)
    loss = (F.cross_entropy(out, y, reduction="none") * weight).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    return torch.stack([loss.detach(), norm])


def schedule(language, y):
    """Upweight Chinese requests, balance classes without changing within-language totals."""
    lang = language.detach().cpu().numpy()
    absent = (y == 2).detach().cpu().numpy()
    n = np.where(lang == 1, 8, 1)
    idx = np.repeat(np.arange(len(n)), n)
    w = np.zeros(len(n), np.float64)
    for name in (0, 1):
        take = lang == name
        for missing in (True, False):
            group = take & (absent == missing)
            if not group.any():
                raise ValueError("Need both types in both languages")
            w[group] = int(take.sum()) / (2 * int(group.sum()))
    assert (w > 0).all() and np.isclose(w[idx].sum(), len(idx))
    rng = np.random.Generator(np.random.PCG64(SEED))
    plan = np.stack([rng.permutation(idx) for _ in range(6)]).astype("<i8")
    fingerprint = sha256(plan.tobytes()).hexdigest()
    return (
        torch.as_tensor(plan, device=y.device),
        torch.as_tensor(w, device=y.device, dtype=torch.float32),
        fingerprint,
    )


def trial(reader, lesson):
    check = {0, len(lesson.plan) - 1}
    for j in (1, 2):
        check.add(max(range(len(lesson.plan)), key=lambda i: lesson.plan[i][j]))
    checks = []
    for i in sorted(check):
        _, field = lesson.batch(i)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            raw = reader(field)
        sample = observe(reader, field)
        winner = raw.argmax(1)
        p = (raw.max(-1).values - raw.logsumexp(-1)).exp()
        assert torch.equal(sample.site, winner) and torch.equal(sample.concentration, p)
        assert sample.features.isfinite().all()
        entry = dict(
            marks=field.marks.shape[1],
            words=field.words.shape[1],
            examples=len(p),
            exact=int(torch.eq(sample.site, winner).sum()),
        )
        target = torch.arange(len(p), device=p.device) % 3
        for arm in ARMS:
            head, opt, count = fresh(arm, sample.features)
            initial = head.net[0].weight.detach().clone()
            loss, norm = step(head, opt, sample.features, target, torch.ones_like(p))
            assert torch.isfinite(norm) and norm > 0 and loss > 0 and torch.isfinite(loss)
            assert all(torch.isfinite(w).all() for w in head.parameters())
            assert not torch.equal(initial, head.net[0].weight)
            entry[arm] = dict(loss=float(loss), gradient=float(norm), **count)
        assert all(p.grad is None for p in reader.parameters())
        checks.append(entry)
    return checks


def train(sample, arm):
    t = perf_counter()
    head, opt, count = fresh(arm, sample.x)
    orders, w, fingerprint = schedule(sample.language, sample.y)
    history = []
    for ix, orders0 in enumerate(orders):
        metrics = []
        for ids in orders0.split(256):
            metrics.append(step(head, opt, sample.x[ids], sample.y[ids], w[ids]))
        numbers = torch.stack(metrics)
        assert numbers.isfinite().all() and numbers[:, 1].min() > 0
        history.append(
            dict(
                examples=len(orders0),
                updates=len(metrics),
                mean_step_loss=float(numbers[:, 0].mean()),
                maximum_gradient=float(numbers[:, 1].max()),
            )
        )
        print(arm, ix + 1, history[-1], flush=True)
    assert all(torch.isfinite(p).all() for p in head.parameters())
    return head.eval().requires_grad_(False), dict(
        schedule=fingerprint, epochs=history, counts=count, seconds=perf_counter() - t
    )


def statepath(arm):
    return c.HOME / (arm + ".safetensors")


def restore(arm, key, device):
    c.pin(statepath(arm), key)
    verifier = Support(scalar=arm == "scalar")
    verifier.load_state_dict(load_file(str(statepath(arm))), strict=True)
    assert all(x.isfinite().all() for x in verifier.state_dict().values())
    return verifier.eval().requires_grad_(False).to(device)


def calibrate_head(values, dev):
    assert torch.isfinite(values).all()
    samples = [
        ("zh" if language else "en", s, y == 2, y == 0)
        for language, s, y in zip(dev.language.tolist(), values.tolist(), dev.y.tolist(), strict=True)
    ]
    return calibrate.select(samples, minimum=CUTOFF)


def fit(reader, vocab, lesson, projection):
    start = perf_counter()
    sample = data.extract(reader, lesson)
    seconds = perf_counter() - start
    small = data.Course("calibration", projection, vocab, lesson.device)
    dev = data.extract(reader, small)
    assert len(sample.y) == 83148 and len(dev.y) == 658
    scores = dict(confidence=dev.concentration)
    runs = {}
    for arm in ARMS:
        model, meta = train(sample, arm)
        weights = statepath(arm)
        assert not weights.exists()
        save_file(model.state_dict(), str(weights))
        key = sha(weights)
        saved = restore(arm, key, lesson.device)
        scores[arm] = saved.odds(dev.x)
        assert torch.equal(model.odds(dev.x), scores[arm])
        runs[arm] = dict(weights=key, bytes=weights.stat().st_size, **meta)
    assert runs["context"]["schedule"] == runs["scalar"]["schedule"]
    assert all(h["examples"] == 100438 and h["updates"] == 393 for h in runs["scalar"]["epochs"])
    rules = {k: calibrate_head(v, dev) for k, v in scores.items()}
    private = c.HOME / "calibration.npz"
    with private.open("xb") as f:
        np.savez(
            f,
            truth=dev.y.cpu().numpy(),
            site=dev.sites.cpu().numpy(),
            language=dev.language.cpu().numpy(),
            **{key: values.cpu().numpy() for key, values in scores.items()},
        )
    return dict(
        canonical_seconds=seconds,
        first_pass_labels={
            k: sample.y[sample.language == j].bincount(minlength=3).tolist()
            for j, k in enumerate(("en", "zh"))
        },
        systems=runs,
        cutoffs=rules,
        calibration=sha(private),
    )


def authenticated(pin):
    c.pin(TRAIN, pin)
    r = read(TRAIN)
    a = r["bindings"]
    assert a == bindings(a["course"])
    c.pin(c.SUMMARY, a["course"])
    c.pin(DEVELOP, r["trial"])
    c.pin(c.BASE, c.BOUND)
    for arm in ARMS:
        c.pin(statepath(arm), r["systems"][arm]["weights"])
    c.pin(c.HOME / "calibration.npz", r["calibration"])
    return r


def main(stage, key):
    start = perf_counter()
    root = bounds(20, True)
    if stage == "trial":
        course = key
        path = DEVELOP
    elif stage == "fit":
        c.pin(DEVELOP, key)
        pre = read(DEVELOP)
        course = pre["bindings"]["course"]
        path = TRAIN
        assert pre["bindings"] == bindings(course) and pre["admitted"]
    else:
        raise ValueError(stage)
    if path.exists() or any(statepath(x).exists() for x in ARMS):
        raise ValueError("Retain prior outcomes")
    projection = c.dataset(course)
    with job(0.8) as worker:
        before = energy(worker.gpus)
        reader, vocab = data.restore(worker.device)
        lesson = data.Course("train", projection, vocab, worker.device)
        if stage == "trial":
            checks = trial(reader, lesson)
            result = dict(probes=checks, admitted=True)
        else:
            result = fit(reader, vocab, lesson, projection) | dict(trial=key)
        result.update(bindings=bindings(course), cost=measured(root, start, worker, before))
    c.paths.save(path, result)
    print(stage, sha(path), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
