"""Learn two occurrence predictors on the same authenticated training leaves."""

from __future__ import annotations
import sys
import time
import math
from collections import Counter, defaultdict
import numpy as np
import torch
from safetensors.torch import save_file

from radial import stream_concordance as net
from radial.stream_match_router import Router
from radial.stream_visual_match import InkStem, CHANNELS
from research import stream_concordance_sources as src
from research import train_stream_match_router as route
from research.stream_neighbor_sources import sha, read, write
from research.stream_writing_draws import gpu, resources

SOURCE = "d67a77f51b5ed66b934faf91c23bd20bfc3123137362bd49a6310fdb62427fb3"
PLAN = "a4d81d86bb0b04756adfc3d7c0f3380a355c03eb91295ff3fe9388f498530101"
BASE = "b2e2e4f553746337d9d99d261a3cb52119990c0fa24134572f0d0cfdf31e35f7"
SEED = 841702
STEPS = 4096
B = 8
C = 12
FIT = src.PUB / "fit.json"
DRAWS = src.ROOT / "draws.npz"
ASSET = {kind: src.ROOT / (kind + ".safetensors") for kind in net.LEARNED}
FILES = (
    "radial/stream_concordance.py",
    "radial/stream_neighbor.py",
    "research/train_stream_concordance.py",
)


def freeze():
    assert __debug__ and sha(src.PUB / "plan.md") == PLAN and sha(src.REC) == SOURCE
    route.attest(BASE)
    return dict(code={s: sha(s) for s in FILES}, plan=PLAN, source=SOURCE, stems=BASE)


def checked(pin):
    if not pin or not __debug__ or pin != sha(FIT):
        raise ValueError("Need fit digest")
    r = read(FIT)
    assert r["bindings"] == freeze()
    assert r["weights"] == {m: sha(f) for m, f in ASSET.items()} and r["draws"] == sha(DRAWS)
    assert r["steps"] == STEPS and r["requests"] == STEPS * B * C and r["seed"] == SEED
    return r


def optics(device):
    config, old = route.attest(BASE)
    a = route.before.first.encoder({}, "original", device)
    b = InkStem.load(route.before.STEM, old["stem"]["digest"], device)
    g = Router.load(route.MODEL, config["state"], device)
    return a, b, g


@torch.no_grad()
def embeddings(opt, bank, device):
    a, b, _ = opt
    pixels = torch.from_numpy(bank)
    x = route.before.bank(a, b, pixels, device).clone()
    y = torch.cat([net.spatial(chunk.to(device)) for chunk in pixels.split(512)])
    assert x.shape == (len(bank), CHANNELS) and y.shape == (len(bank), 4, 144)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return x, y


def roster(rows, steps=STEPS):
    rng = np.random.default_rng(SEED)
    # Page and sample stochasticity are fixed before either optimizer starts.
    n = len(rows)
    width = max(len(o["base"]) for o in rows)
    images = np.zeros((n, 2, width), np.int32)
    labels = np.full((n, width), -1, np.int32)
    bywork = defaultdict(lambda: defaultdict(list))
    ids = {}
    for i, o in enumerate(rows):
        w = len(o["labels"])
        images[i, :, :w] = o["base"], o["jitter"]
        for j, letter in enumerate(o["labels"]):
            if letter:
                term = ids.setdefault(letter, len(ids))
                labels[i, j] = term
                bywork[o["group"]][term].append((i, o["base"][j], o["jitter"][j], o["print"][j]))
    pages = rng.integers(n, size=(steps, B), dtype=np.int32)
    raw = rng.integers(2, size=(steps, B), dtype=np.int32)
    requests = np.full((steps, B, C, 5), -1, np.int32)
    counts = Counter()
    for i, o in enumerate(rows):
        target = Counter(labels[i].tolist())
        all_images = set(o["base"] + o["jitter"])
        sources = {}
        pools = [[], [], []]
        for term, candidates in bywork[o["group"]].items():
            eligible = [
                (p, a, b, c)
                for p, a, b, c in candidates
                if p != i and a not in all_images and b not in all_images
            ]
            if eligible:
                sources[term] = eligible
                pools[min(2, target[term])].append(term)
        use = [k for k, v in enumerate(pools) if v]
        assert use
        counts[str(len(use))] += 1
        loc = np.where(pages == i)
        total = len(loc[0])
        if not total:
            continue
        sample = np.empty((total, C, 5), np.int32)
        rands = rng.random((total, C, 3))
        for u in range(total):
            which = np.resize(use, C)
            rng.shuffle(which)
            for j, t in enumerate(which):
                r1, r2, r3 = rands[u, j]
                term = pools[t][int(r1 * len(pools[t]))]
                p, *variants = sources[term][int(r2 * len(sources[term]))]
                mode = int(r3 * (3 if variants[2] is not None else 2))
                sample[u, j] = term, variants[mode], t, p, mode
        requests[loc] = sample
    assert (requests >= 0).all() and np.all(requests[..., 3] != pages[..., None])
    duplicates = 0
    for idx in range(0, steps, 64):
        s = slice(idx, idx + 64)
        lab = labels[pages[s]][:, :, None, :]
        oracle = lab == requests[s, ..., 0, None]
        duplicates += int(
            np.sum(oracle & (images[pages[s], raw[s]][:, :, None, :] == requests[s, ..., 1, None]))
        )
        assert (np.minimum(2, oracle.sum(-1)) == requests[s, ..., 2]).all()
    assert duplicates == 0
    summary = dict(
        pages_by_available_classes=dict(counts),
        donor_variants=np.bincount(requests[..., 4].ravel(), minlength=3).tolist(),
        class_counts=np.bincount(requests[..., 2].ravel(), minlength=3).tolist(),
        matched_image_collisions=duplicates,
    )
    return dict(images=images, labels=labels, pages=pages, raw=raw, requests=requests), summary


def optimize(x, y, samples):
    start = time.perf_counter()
    device = x.device
    torch.manual_seed(SEED)
    layers = {k: net.Matcher(k).to(device) for k in net.LEARNED}
    parameters = {k: sum(p.numel() for p in m.parameters()) for k, m in layers.items()}
    assert max(parameters.values()) <= 20000
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.01, fused=True)
        for k, m in layers.items()
    }
    data = {k: torch.from_numpy(v).to(device, torch.long) for k, v in samples.items()}
    history = []
    running = {k: torch.zeros(3, device=device) for k in layers}
    for step in range(1, STEPS + 1):
        lr = 0.003 * (
            step / 160
            if step <= 160
            else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - 160) / (STEPS - 160)))
        )
        i = data["pages"][step - 1]
        ids = data["images"][i, data["raw"][step - 1]]
        labels = data["labels"][i]
        req = data["requests"][step - 1]
        cues = req[..., 1]
        gold = req[..., 0, None] == labels[:, None, :]
        live = (labels[:, None, :] >= 0).expand_as(gold)
        pairs = net.local(x[cues], x[ids], cues[:, :, None] == ids[:, None, :], y[cues], y[ids])
        for kind, layer in layers.items():
            opt = opts[kind]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            pieces = net.objective(layer(pairs, live), live, gold)
            loss = pieces.sum()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(layer.parameters(), 2.0, error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            opt.step()
            running[kind] += torch.cat((pieces.detach(), norm.view(1)))
        if step % 128 == 0:
            rec = dict(
                step=step,
                seconds=time.perf_counter() - start,
                lr=lr,
                means={k: (a / 128).tolist() for k, a in running.items()},
            )
            print(rec, flush=True)
            history.append(rec)
            for a in running.values():
                a.zero_()
            assert rec["seconds"] < 5300
    for k, m in layers.items():
        assert all(torch.isfinite(p).all() for p in m.parameters())
        save_file({name: v.detach().cpu() for name, v in m.state_dict().items()}, ASSET[k])
        restored = net.Matcher.load(k, ASSET[k], sha(ASSET[k]), device)
        assert torch.equal(restored(pairs, live), m(pairs, live))
    return dict(parameters=parameters, seconds=time.perf_counter() - start, history=history)


def main(pin):
    if pin != SOURCE or any(f.exists() for f in (FIT, DRAWS, *ASSET.values())):
        raise ValueError("Require a new, registered fit")
    t = time.perf_counter()
    with gpu() as (run, root):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        bindings = freeze()
        z = src.check("train", pin)
        rows = src.records("train", z, "pages")
        data, counts = roster(rows)
        np.savez_compressed(DRAWS, **data)
        print("Fixed draws", counts, sha(DRAWS), flush=True)
        opt = optics(run.device)
        x, y = embeddings(opt, src.bank("train", z), run.device)
        print("Frames", x.shape, y.shape, time.perf_counter() - t, flush=True)
        learning = optimize(x, y, data)
        assert bindings == freeze() and time.perf_counter() - t < 5400
        r = resources(run, root, t)
        assert r["host"] <= 16 * 2**30 and r["swap"] == 0
        write(
            FIT,
            dict(
                bindings=bindings,
                draws=sha(DRAWS),
                weights={k: sha(v) for k, v in ASSET.items()},
                steps=STEPS,
                seed=SEED,
                requests=STEPS * B * C,
                schedule=counts,
                learning=learning,
                resources=r,
            ),
        )
        checked(sha(FIT))
        print(sha(FIT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
