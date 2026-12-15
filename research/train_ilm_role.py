"""Matched directions versus in-corpus permutations, with identical batches."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import math
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from radial.ilm import orient
from research import prepare_ilm_role as data, train_ilm_pairs as prior, stream_runtime
from research.ilm_biography_data import check, read, write, sha

JOBS = data.PUBLIC / "jobs.json"
FIT = data.PUBLIC / "fit.json"
EPOCHS = 12
BATCH = 256
RATE = 0.0015
MAX_GRAD = 1.0
SAFETY = 0.46


def identity(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def permutation(corpus, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(corpus), dtype=np.int64)
    for code in range(len(data.NAMES) - 1):
        a = rng.permutation(np.flatnonzero(corpus == code))
        if len(a) < 2:
            raise ValueError("Cannot move a singleton")
        idx[a] = np.roll(a, int(rng.integers(1, len(a))))
    check(
        np.array_equal(np.sort(idx), np.arange(len(idx))) and np.array_equal(corpus, corpus[idx]),
        "strata",
    )
    check(
        np.array_equal(idx == np.arange(len(idx)), corpus == data.NAMES.index("book")), "fixed examples"
    )
    return idx


def order(lengths, seed):
    """Batch by width in random chunks. Do not drop the final partial batch."""
    rng = np.random.default_rng(seed)
    chunk = BATCH * 24
    for _ in range(EPOCHS):
        plan = rng.permutation(len(lengths))
        for i in range(0, len(plan), chunk):
            v = plan[i : i + chunk]
            plan[i : i + chunk] = v[np.argsort(lengths[v], kind="stable")]
        blocks = [plan[i : i + BATCH] for i in range(0, len(plan), BATCH)]
        rng.shuffle(blocks)
        yield blocks


def schedule(sizes, seed):
    digest = sha256()
    times = 0
    cells = 0
    for epoch in order(sizes, seed):
        check(np.array_equal(np.sort(np.concatenate(epoch)), np.arange(len(sizes))), "once per epoch")
        for block in epoch:
            width = int(sizes[block].max())
            digest.update(np.array([len(block), width, *block], dtype="<i4").tobytes())
            times += 1
            cells += width * len(block)
    return dict(digest=digest.hexdigest(), steps=times, questions=len(sizes) * EPOCHS, padded=cells)


def rate(number, steps):
    n = max(1, math.ceil(steps * 0.05))
    if number <= n:
        return RATE * number / n
    return RATE * (0.1 + 0.9 * (1 + math.cos(math.pi * (number - n) / (steps - n))) / 2)


def init(seed, scale):
    torch.manual_seed(seed)
    predictor = orient.Compass()
    predictor.scale.copy_(torch.from_numpy(scale))
    return predictor


def config(pin):
    src = data.signed(pin)
    settings = {}
    with np.load(data.PACK, allow_pickle=False) as x:
        size, c, scale = x["sizes"], x["source"], x["scale"]
    check(len(size) == src["n"] and src["width"] == size.max(), "enrollment")
    for seed in data.SEEDS:
        m = init(seed, scale)
        n = sum(p.numel() for p in m.parameters())
        check(n < 80000, "parameter budget")
        settings[str(seed)] = dict(
            schedule=schedule(size, seed),
            initial=prior.tools.signature(m),
            shuffle=identity(permutation(c, seed)),
        )
    return dict(
        course=pin,
        code={
            str(Path(f)): sha(f)
            for f in (
                __file__,
                prior.__file__,
                prior.corpus.__file__,
                prior.tools.__file__,
                stream_runtime.__file__,
            )
        },
        parameters=n,
        epochs=EPOCHS,
        batch=BATCH,
        rate=RATE,
        max_gradient=MAX_GRAD,
        arms=list(data.ARMS),
        seeds=settings,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )


def register(pin):
    start = data.paper.optics.begin()
    check(__debug__ and not JOBS.exists(), "existing registration")
    cfg = config(pin)
    write(JOBS, cfg)
    print(sha(JOBS), cfg["parameters"], data.paper.optics.cost(start))


def location(seed, name):
    check(name in data.ARMS and seed in data.SEEDS, "fit address")
    return data.LOCAL / (name + "-" + str(seed) + ".safetensors")


class Course:
    def __init__(self, device):
        self.device = device
        with np.load(data.PACK, allow_pickle=False) as x:
            self.sizes = x["sizes"]
            self.source = x["source"]
            self.scale = x["scale"]
            lens = torch.from_numpy(self.sizes).long()
            self.widths = lens.to(device)
            self.codes = torch.from_numpy(x["keys"].astype(np.int32)).to(device)
            self.indices = (lens.cumsum(0) - lens).to(device)
            self.tick = torch.arange(int(self.sizes.max()), device=device)
            self.directions = (
                orient.target(torch.from_numpy(x["delta"]), torch.from_numpy(self.scale))
                .float()
                .to(device)
            )
            eye = data.paired.Reader.load(data.WEIGHT, data.bindings()[str(data.WEIGHT)]).model.visual
            # The same CPU optical palette is used for both workers.
            with torch.no_grad():
                self.table = (
                    orient.local_features(eye, torch.from_numpy(x["images"])).contiguous().to(device)
                )
        self.pal = identity(self.table.cpu().numpy())
        check(self.directions.isfinite().all() and self.table.isfinite().all(), "finite arrays")

    def batch(self, ids):
        n = int(self.sizes[ids].max())
        rows = torch.as_tensor(ids, device=self.device)
        m = self.widths[rows]
        t = self.tick[:n][None, :]
        pos = (self.indices[rows, None] + t).masked_fill(t >= m[:, None], 0)
        return rows, self.table[self.codes[pos].long()], m

    def target(self, name, seed, cfg):
        if name == "matched":
            return self.directions
        idx = permutation(self.source, seed)
        check(identity(idx) == cfg["shuffle"], "shuffle")
        return self.directions[torch.as_tensor(idx, device=self.device)]


@torch.inference_mode()
def scores(course, model, goal, seed):
    outputs = torch.zeros_like(goal)
    for ids in next(order(course.sizes, seed)):
        rows, x, m = course.batch(ids)
        outputs[rows] = model(x, m)
    y = outputs.cpu().numpy()
    given = goal.cpu().numpy()
    actual = course.directions.cpu().numpy()
    results = {}
    for j, name in enumerate(data.NAMES):
        keep = course.source == j
        section = y[keep]
        check(np.isfinite(section).all(), "predictions")

        def cosine(direction):
            return float((section * direction[keep]).sum(-1).mean())

        results[name] = dict(
            target_rank=data.rank(actual[keep]),
            prediction_rank=data.rank(section),
            matched_cosine=cosine(actual),
            training_cosine=cosine(given),
            digest=identity(section),
        )
    return results


def one(worker, course, arm, seed, config, device):
    m = init(seed, course.scale).to(worker.device)
    before = prior.tools.signature(m)
    check(before == config["initial"], "identical starting point")
    opt = torch.optim.AdamW(m.parameters(), lr=RATE, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    target = course.target(arm, seed, config)
    h = []
    step = 0
    total = config["schedule"]["steps"]
    moved = (course.directions != target).any(-1)
    changes = data.counts(np.where(moved.cpu().numpy(), course.source, 255))
    worker.barrier()
    power0 = prior.corpus.energy(device)
    torch.cuda.synchronize()
    t0 = perf_counter()
    for j, blocks in enumerate(order(course.sizes, seed)):
        size = 0
        metrics = []
        for ids in blocks:
            step += 1
            opt.param_groups[0]["lr"] = rate(step, total)
            ids, x, width = course.batch(ids)
            opt.zero_grad(set_to_none=True)
            y = m(x, width)
            similarity = (y * target[ids]).sum(-1)
            loss = 1 - similarity.mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), MAX_GRAD, foreach=True)
            opt.step()
            size += len(ids)
            metrics.append(torch.stack((similarity.detach().sum(), norm.detach())))
        a = torch.stack(metrics)
        check(size == len(course.sizes) and a.isfinite().all(), "complete epoch")
        row = dict(
            epoch=j + 1,
            step=step,
            n=size,
            cosine=float(a[:, 0].sum() / size),
            peak_gradient=float(a[:, 1].max()),
            wall=perf_counter() - t0,
        )
        h.append(row)
        print(arm, seed, j + 1, step, round(row["wall"], 2), round(row["cosine"], 6), flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - t0
    power1 = prior.corpus.energy(device)
    check(step == total and all(torch.isfinite(p).all() for p in m.parameters()), "complete training")
    f = location(seed, arm)
    check(not f.exists(), "new output")
    save_file(m.state_dict(), str(f))
    copy = init(seed, course.scale)
    copy.load_state_dict(load_file(str(f)))
    final = prior.tools.signature(m)
    check(before != final == prior.tools.signature(copy), "restored parameters")
    proof = scores(course, m.eval(), target, seed)
    return dict(
        arm=arm,
        seed=seed,
        steps=step,
        palette=course.pal,
        initial=before,
        terminal=final,
        direction_changes=changes,
        history=h,
        seconds=elapsed,
        board=[power0, power1],
        weights=sha(f),
        bytes=f.stat().st_size,
        end=proof,
    )


def train(pin):
    start = perf_counter()
    check(__debug__ and sha(JOBS) == pin and not FIT.exists(), "registration")
    reg = read(JOBS)
    check(reg == config(reg["course"]), "release")
    with stream_runtime.job(SAFETY) as worker:
        check(worker.world in (1, 2) and torch.get_num_threads() == 1, "one or two cards")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        course = Course(worker.device)
        device = [worker.gpus[worker.rank]]
        worker.barrier()
        all_runs = []
        for seed in data.SEEDS:
            assigned = data.ARMS if worker.world == 1 else [data.ARMS[worker.rank]]
            results = [one(worker, course, n, seed, reg["seeds"][str(seed)], device) for n in assigned]
            both = [r for block in worker.objects(results) for r in block]
            check(
                [r["arm"] for r in both] == list(data.ARMS) and both[0]["palette"] == both[1]["palette"],
                "matched optics",
            )
            check(all(q["initial"] == both[0]["initial"] for q in both), "matched initial values")
            all_runs.extend(both)
        records = worker.objects(prior.guard(start))
        if not worker.rank:
            check(sha(JOBS) == pin, "unchanged manifest")
            write(FIT, dict(registration=pin, training=reg["course"], cost=records, runs=all_runs))
            print(sha(FIT), records)
        worker.barrier()


def terminal(pin):
    check(sha(FIT) == pin, "terminal seal")
    r = read(FIT)
    check(sha(JOBS) == r["registration"] and config(r["training"]) == read(JOBS), "trained model")
    keys = [(seed, arm) for seed in data.SEEDS for arm in data.ARMS]
    for (seed, arm), run in zip(keys, r["runs"], strict=True):
        check(
            seed == run["seed"] and arm == run["arm"] and sha(location(seed, arm)) == run["weights"],
            "terminal parameters",
        )
    return r


if __name__ == "__main__":
    {"register": register, "train": train}[sys.argv[1]](*sys.argv[2:])
