"""Estimate both recurrent-sign laws from BIRD training and domain text only."""

from __future__ import annotations
import time
import sys
from collections import Counter
import math
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from radial.stream_recurrence import LocalLaw, RecurrentSign, START, PAD, OTHER, REPEAT, WINDOW, R
from research.stream_bronze import (
    PUBLIC,
    LOCAL,
    digest,
    projection,
    lines,
    authenticate,
    safe,
    HAN,
    MISSING,
)
from research.emit_stream_inline import receipt
from research.stream_legend import write, sha

SOURCE = "21f23bc2eebc6f7f64153559ee774af2f54255fbe7c6ef0a2a42bdb92b5d11c2"
PLAN = "14009b1eb67ec876bcdc5e60d8dde15126241764ee46134903c7eb08c7bcf6e6"
FIT = PUBLIC / "fit.json"
MODEL = LOCAL / "model"
SEED = 20261230
BATCH = 768


def check(pin):
    if pin != SOURCE or sha(PUBLIC / "learner.md") != PLAN:
        raise ValueError("Reservation changed")
    authenticate(pin)


def signature():
    return {
        f: sha(f)
        for f in [
            "research/train_stream_recurrence.py",
            "radial/stream_recurrence.py",
            "research/stream_bronze.py",
            "radial/stream_factor_code.py",
            "radial/stream_tape.py",
            "radial/stream_folio.py",
        ]
    }


def reservation(row):
    return int(digest(row.encode()), 16) % 8 == 0


def data():
    task = list(map(projection, lines("train")))
    hold = {t for t in task if reservation(t)}
    val = [t for t in task if t in hold]
    train = [t for t in task if t not in hold]
    domain = [s for row in lines("background") if (s := projection(row)) and s not in hold]
    return train, val, domain


def symbol_prior(train, background):
    task = Counter("".join(train))
    more = Counter("".join(background))
    total = (set(task) | set(more)) - {MISSING}
    symbols = sorted(c for c in total if HAN.fullmatch(c))
    domain = np.array([more[k] + 0.02 for k in symbols], np.float64)
    base = np.array([task[k] for k in symbols], np.float64)
    prior = base + 0.08 + 1024 * domain / domain.sum()
    return symbols + sorted(total - set(symbols)), prior / prior.sum(), base.astype("i8")


def encode(rows, alphabet, width, first=False):
    # Rows have one source position per symbol. Every copy of the
    # centre in its visible window becomes the same anonymous handle.
    lookup = {s: j + START for j, s in enumerate(alphabet)}
    data = np.empty((sum(map(len, rows)), WINDOW + 1), dtype=np.int32)
    used = 0
    absent = 0
    for s in rows:
        row = np.array([lookup.get(x, OTHER) for x in s], dtype=np.int32)
        y = row - START
        pos = np.where((y >= 0) & (y < width))[0]
        if first:
            sset = set(s)
            absent += sum(bool(HAN.fullmatch(c)) for c in sset if c not in lookup)
            pos = np.sort(pos[np.unique(row[pos], return_index=True)[1]])
        if not len(pos):
            continue
        padded = np.zeros(len(s) + WINDOW, dtype=np.int32) + PAD
        padded[R:-R] = row
        spans = np.lib.stride_tricks.sliding_window_view(padded, WINDOW + 1)[pos]
        n = len(pos)
        block = data[used : used + n]
        block[:, :R] = spans[:, :R]
        block[:, R:-1] = spans[:, R + 1 :]
        view = block[:, :-1]
        view[view == row[pos, None]] = REPEAT
        block[:, -1] = y[pos]
        used += n
    return data[:used], absent


def optimize(net, xp, bg, task):
    net.train()
    # Deterministic CPU permutation. A full epoch includes the small last batch.
    rng = np.random.Generator(np.random.PCG64(SEED))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, betas=(0.9, 0.98), weight_decay=0.025)
    curve = []
    start = time.perf_counter()
    steps = 0
    tokens = 0
    for domain, text, epochs, lr, size in (
        ("background", bg, 2, 0.003, BATCH),
        ("inscriptions", task, 12, 0.0018, 256),
    ):
        samples = torch.from_numpy(text.astype("i8"))
        for epoch in range(epochs):
            order = rng.permutation(len(text))
            total = 0.0
            hits = 0
            for j in range(0, len(samples), size):
                progress = (epoch + j / len(samples)) / epochs
                rate = (
                    lr
                    * min(1.0, 0.1 + progress * 18)
                    * (0.15 + 0.85 * math.cos(math.pi * progress / 2) ** 2)
                )
                for group in opt.param_groups:
                    group["lr"] = rate
                batch = samples[order[j : j + size]]
                x, y = batch[:, :-1], batch[:, -1]
                opt.zero_grad(set_to_none=True)
                logits = net(x, xp)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                hits += int((logits.detach().argmax(1) == y).sum())
                total += float(loss.detach()) * len(x)
                tokens += len(y)
                steps += 1
                if steps % 128 == 0:
                    print(
                        domain,
                        steps,
                        tokens,
                        round(total / (j + len(batch)), 5),
                        round(time.perf_counter() - start, 1),
                    )
            curve.append(
                dict(
                    part=domain,
                    epoch=epoch + 1,
                    targets=len(samples),
                    loss=total / len(samples),
                    top1=hits / len(samples),
                    steps=steps,
                    exposures=tokens,
                    seconds=time.perf_counter() - start,
                )
            )
            print("epoch", curve[-1])
    return curve


def select(model, dev):
    candidates = np.arange(5, dtype="f8") / 4
    cost = np.zeros(5)
    top = np.zeros(5, dtype="i8")
    for i in range(0, len(dev), 96):
        rows = dev[i : i + 96]
        labels = rows[:, -1]
        p, q, _ = model.distributions(rows[:, :-1])
        for mat in [p, q]:
            if not ((mat > 0).all() and np.allclose(mat.sum(1), 1.0, atol=1e-10, rtol=0)):
                raise ValueError("Lost support")
        for j, t in enumerate(candidates):
            prob = p * (1 - t) + q * t
            cost[j] -= np.log(prob[np.arange(len(labels)), labels]).sum()
            top[j] += (prob.argmax(1) == labels).sum()
    model.weight = float(candidates[cost.argmin()])
    return dict(
        neural=model.weight,
        nats=(cost / len(dev)).tolist(),
        correct=top.tolist(),
        validation=len(dev),
        grid=candidates.tolist(),
    )


def main(pin):
    start = time.perf_counter()
    cg = safe()
    check(pin)
    if FIT.exists() or MODEL.exists():
        raise FileExistsError("Old sign-scoring fit")
    binding = signature()
    torch.manual_seed(SEED)
    train, val, domain = data()
    alphabet, prior, base = symbol_prior(train, domain)
    if len(alphabet) > 65530:
        raise ValueError("unexpected alphabet")
    n = len(prior)
    net = LocalLaw(len(alphabet) + START, n)
    params = sum(p.numel() for p in net.parameters())
    if params > 1500000:
        raise ValueError("parameter cap")
    print("positions", len(alphabet), n, len(train), len(val), len(domain), params)
    x, _ = encode(train, alphabet, n)
    dev, absent = encode(val, alphabet, n, True)
    bg, _ = encode(domain, alphabet, n)
    print("targets", len(x), len(bg), len(dev), absent)
    assert np.array_equal(np.bincount(x[:, -1], minlength=n), base)
    curve = optimize(net, torch.tensor(np.log(prior), dtype=torch.float32), bg, x)
    model = RecurrentSign(alphabet, prior, net, x, 0.0)
    metrics = select(model, dev)
    assert signature() == binding
    print("selection", metrics)
    MODEL.mkdir(parents=True)
    save_file(net.state_dict(), MODEL / "reader.safetensors")
    np.savez_compressed(
        MODEL / "counts.npz",
        windows=x.astype("u2"),
        chars=np.array(list(map(ord, alphabet)), "u4"),
        prior=prior,
    )
    assets = {f: sha(MODEL / f) for f in ("reader.safetensors", "counts.npz")}
    write(
        MODEL / "model.json",
        dict(files=assets, neural=model.weight, sources=pin, law=PLAN, inputs=binding),
    )
    card = sha(MODEL / "model.json")
    restored = RecurrentSign.load(MODEL, card)
    for old, new in zip(model.logs(dev[:32, :-1]), restored.logs(dev[:32, :-1]), strict=True):
        assert np.array_equal(old, new)
    write(
        FIT,
        dict(
            model=card,
            files=assets,
            inputs=binding,
            law=PLAN,
            material=pin,
            seed=SEED,
            params=params,
            classes=n,
            vocabulary=len(alphabet),
            training=dict(
                task=len(train),
                validation=len(val),
                domain=len(domain),
                task_characters=len(x),
                domain_characters=len(bg),
            ),
            bytes={f: (MODEL / f).stat().st_size for f in (*assets, "model.json")},
            curve=curve,
            validation_absent=absent,
            selection=metrics,
            cost=receipt(cg, start),
        ),
    )
    print("terminal", sha(FIT), card, receipt(cg, start))


if __name__ == "__main__":
    main(sys.argv[1])
