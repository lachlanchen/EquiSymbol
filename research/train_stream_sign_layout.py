"""One 4090 D. Same small eye. Negative examples formed in page space."""

from __future__ import annotations

from math import cos, pi
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.stream_one_sign import Sensor, Single, cutoff
from research import reserve_stream_sign_layout as material, train_stream_one_sign as first
from research.stream_runtime import job
from research.stream_legend import sha, write, read
from research.train_stream_corpus import energy
from research.stream_foreign_features import resources

HERE = material.HOME
OUT = material.PUB / "fit.json"
FROZEN = HERE / "terminal.safetensors"
VAL = HERE / "calibration.npz"
SCRIPT = "research/train_stream_sign_layout.py"
TEST = "tests/test_stream_sign_layout.py"


def controls():
    return {
        **first.controls(),
        SCRIPT: sha(SCRIPT),
        TEST: sha(TEST),
        material.SCRIPT: sha(material.SCRIPT),
    }


def loss_per_side(logits, n):
    if logits.ndim != 1 or not 0 < n < len(logits):
        raise ValueError("Both signs and panels required")
    return (F.softplus(-logits[:n]).mean() + F.softplus(logits[n:]).mean()) / 2


def choose(epoch, a):
    """All four layouts at each sign, across axes on alternate passes."""
    return (a + epoch) % 4


def tensors(state, device):
    n = state["pairs"]["per_layout"]
    m = state["pages"]["planes"]
    path = material.MATERIAL

    def stream(name, dtype, shape):
        buf = np.memmap(path / name, dtype, mode="c")
        return torch.from_numpy(buf.reshape(shape)).to(device)

    plane = stream("pairs.u8", "u1", (4, n, 48, 48))
    ratios = stream("aspects.f32", "<f4", (4, n))
    pages = stream("pages.u8", "u1", (m, 48, 48))
    aspects = stream("page_aspects.f32", "<f4", (m,))
    mask = np.asarray([r["cal"] for r in read(path / "page_ids.json")], bool)
    assert len(mask) == m
    fit, cal = [torch.as_tensor(np.flatnonzero(mask == b), device=device) for b in (False, True)]
    return plane, ratios, pages, aspects, fit, cal


def report(pos, neg, book):
    if pos.ndim != 1 or neg.shape != (4, len(pos)) or book.ndim != 1 or not len(book):
        raise ValueError("Unmatched calibration images")
    joined = np.concatenate((neg.ravel(), book))
    threshold = cutoff(joined)
    assert int((joined > threshold).sum()) <= len(joined) // 100
    return dict(
        threshold=threshold,
        singles=len(pos),
        pairs=neg.size,
        pages=len(book),
        single_hits=int((pos > threshold).sum()),
        false_pairs=(neg > threshold).sum(axis=1).tolist(),
        false_pages=int((book > threshold).sum()),
    )


@torch.no_grad()
def calibration(net, data, draw, ids, generator):
    plane, ratios, pages, aspects, _, val = data
    pos = first.validation(net, draw, ids, generator)[0].copy()

    def measure(p, r):
        return (
            torch.cat([net(p[j : j + 512], r[j : j + 512]).sigmoid() for j in range(0, len(p), 512)])
            .cpu()
            .numpy()
        )

    neg = np.stack([measure(plane[k, ids], ratios[k, ids]) for k in range(4)])
    book = measure(pages[val], aspects[val])
    result = report(pos, neg, book)
    np.savez(VAL, pos=pos, neg=neg, book=book)
    return result


def fit(planes, links, s, device):
    data = tensors(s, device)
    pairs, ratios, books, aspects, fit_pages, _ = data
    draw = first.Sheets(torch.from_numpy(np.array(planes)).to(device))
    torch.manual_seed(first.SEED)
    rng, cal, prng = [
        torch.Generator(device=device).manual_seed(first.SEED + offset) for offset in [1, 2, 3]
    ]
    train, validation = [
        torch.as_tensor(np.flatnonzero(links[:, 2] == i), device=device) for i in [0, 1]
    ]
    net = Single().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02, fused=True)
    net = net.to(memory_format=torch.channels_last)
    count = sum(p.numel() for p in net.parameters())
    budget = first.PASSES * ((len(train) + first.HALF - 1) // first.HALF)
    assert count == 68889 and budget == 2200 and len(train) == 281195 and len(validation) == 14700
    step = 0
    rounds = []
    t = perf_counter()
    for epoch in range(first.PASSES):
        totals = torch.zeros(5, device=device, dtype=torch.float64)
        sampled = []
        net.train()
        for a, b in first.cycles(train, rng):
            n = len(a)
            d = choose(epoch, a)
            t_ids = fit_pages[
                torch.randint(len(fit_pages), ((n + 7) // 8,), generator=prng, device=device)
            ]
            sampled.append(t_ids)
            # Preserve every positive draw and its exposure order in the first trial.
            old, r, _ = draw(a, b, rng)
            x = torch.cat((old[:n], pairs[d, a], books[t_ids]))
            ratio = torch.cat((r[:n], ratios[d, a], aspects[t_ids]))
            warm = min((step + 1) / max(1, int(0.03 * budget)), 1.0)
            frac = max(step / budget - 0.03, 0) / 0.97
            opt.param_groups[0]["lr"] = 0.002 * warm * (0.05 + 0.95 * 0.5 * (1 + cos(pi * frac)))
            opt.zero_grad(set_to_none=True)
            logits = net(x, ratio)
            loss = loss_per_side(logits, n)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                totals += torch.stack(
                    (
                        loss.detach() * n,
                        norm,
                        (logits[:n] > 0).sum(),
                        (logits[n : 2 * n] <= 0).sum(),
                        (logits[2 * n :] <= 0).sum(),
                    )
                ).double()
            step += 1
        assert bool(totals.isfinite().all())
        drawn = torch.cat(sampled).cpu().numpy()
        nll, norms, positive, negative, correct = totals.tolist()
        log = dict(
            epoch=epoch + 1,
            per_sign=len(train),
            loss=nll / len(train),
            norm_sum=norms,
            positive_hits=int(positive),
            pair_hits=int(negative),
            page_hits=int(correct),
            pages=len(drawn),
            distinct_pages=int(len(np.unique(drawn))),
            order=material.sign.h(drawn.astype("<u4").tobytes()),
        )
        rounds.append(log)
        print(log, round(perf_counter() - t, 2), flush=True)
    assert step == budget and all(bool(v.isfinite().all()) for v in net.state_dict().values())
    selection = calibration(net, data, draw, validation, cal)
    return net, dict(
        parameters=count, steps=step, passes=rounds, calibration=selection, validation=sha(VAL)
    )


def verify(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Need signed final fit")
    state = read(OUT)
    assert state["code"] == controls() and state["design"] == material.RULE
    material.check(state["material"])
    assert state["weights"] == sha(FROZEN) and state["validation"] == sha(VAL)
    with np.load(VAL, allow_pickle=False) as a:
        assert state["calibration"] == report(a["pos"], a["neg"], a["book"])
    return state


def main(pin):
    st = perf_counter()
    first.admitted()
    code = controls()
    assert all(not p.exists() for p in [FROZEN, OUT, VAL])
    s = material.check(pin)
    planes, links = material.sign.signs(material.FIRST)
    with job(0.46) as owner:
        assert owner.gpus == (0,)
        start = energy(owner.gpus)
        net, info = fit(planes, links, s, owner.device)
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, FROZEN)
        restored = Sensor.open(FROZEN, sha(FROZEN), info["calibration"]["threshold"]).net
        assert all(
            torch.equal(x.cpu(), y)
            for x, y in zip(net.state_dict().values(), restored.state_dict().values(), strict=True)
        )
        torch.cuda.synchronize()
        run = resources(st)
        assert run["reserved"] <= 12 * 2**30 and run["wall_seconds"] <= 3600 and run["swap"] == 0
        stamp = dict(
            **info,
            weights=sha(FROZEN),
            size=FROZEN.stat().st_size,
            design=material.RULE,
            code=code,
            seed=first.SEED,
            material=pin,
            cost=run,
            energy=[start, energy(owner.gpus)],
        )
        assert controls() == code
        write(OUT, stamp)
        print(sha(OUT), info["calibration"], run, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
