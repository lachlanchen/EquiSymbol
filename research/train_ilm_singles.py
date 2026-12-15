"""Adapt the existing visible action heads on every complete illustrated program."""

from collections import defaultdict
from hashlib import sha256
from math import ceil, cos, pi
import sys
from time import perf_counter

import numpy as np
import torch
from radial import stream_written_page as pen
from radial.ilm import singles
from research import (
    enroll_ilm_singles as data,
    stream_reply_illustrations as books,
    stream_visible_training as train,
)
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import read, write, sha

PANEL = "8590b2d9adac4c14046c039d6e94b40b8b35da6c0292b6b9f548d61e6eed915b"
WRITER = "f9396a21b4ff61ae76f6e9751379d80164d59844764a89a75f974522cd707415"
TRAINING = "24c7471e9616291b15c5f912ccb52932de0858ad1e7904a9b07a8bd8887a53ba"
ARMS = ("continued", "single")
SEED = 8125235
CODE = (
    "research/train_ilm_singles.py",
    "radial/ilm/singles.py",
    "research/stream_visible_training.py",
    "research/stream_reply_illustrations.py",
    "research/stream_reply_illustrations.cpp",
    "research/stream_reply_spans.cpp",
    "radial/stream_visible_reply.py",
    "radial/stream_written_page.py",
    "radial/stream_visible_steps.py",
    "research/stream_runtime.py",
)
BASE = data.BASE
LOCAL = data.LOCAL


def files(arm):
    if arm not in ARMS:
        raise ValueError("Unknown alignment")
    return BASE / (arm + ".fit.json"), LOCAL / (arm + ".safetensors")


def binding(panel, arm):
    if (
        not __debug__
        or arm not in ARMS
        or panel != PANEL
        or sha(data.REG) != panel
        or sha(BASE / "protocol.md") != data.PROTOCOL
        or not read(data.REG)["qualified"]
    ):
        raise ValueError("Need the full preregistered cohort")
    return dict(
        panel=panel,
        study=data.PROTOCOL,
        writer=WRITER,
        curriculum=TRAINING,
        training=books.ORIGINAL,
        code={p: sha(p) for p in CODE},
        arm=arm,
        seed=SEED,
    )


def train_assets():
    books.certify(TRAINING)
    return {
        str(k): sha(k)
        for k in (
            train.d.TYPED,
            train.teacher.HERE / "extra.safetensors",
            train.mixed.HERE / "atlas.safetensors",
            train.pre.material.ATLAS,
        )
    }


def verified(pin, arm):
    card, path = files(arm)
    if not __debug__ or sha(card) != pin:
        raise ValueError("Need the independent head digest")
    state = read(card)
    if (
        binding(PANEL, arm) != state["bindings"]
        or sha(path) != state["terminal"]
        or len(state["passes"]) != 3
        or any(p["requests"] != 129440 for p in state["passes"])
    ):
        raise ValueError("Changed adaptation")
    return state


def buckets(stats, epoch):
    if stats.ndim != 2 or stats.shape[1] != 10 or stats.dtype.kind not in "iu" or epoch not in (0, 1, 2):
        raise ValueError("Need the physical program size inventory")
    g = defaultdict(list)
    for i, r in enumerate(stats):
        n, t = int(r[8]), int(r[0])
        if not 1 <= n <= 4096 or not 1 <= t <= 2048:
            raise ValueError("No truncation")
        g[((n + 127) // 128 * 128, (t + 7) // 8 * 8)].append(i)
    rng = np.random.Generator(np.random.PCG64(SEED + epoch))
    queue = []
    for (n, t), indices in sorted(g.items()):
        # Bound the page, decisions and dense address matrices separately.
        count = max(1, min(128, 65536 // n, 8192 // t, 4194304 // (n * t)))
        ids = np.array(indices, dtype=np.int64)
        rng.shuffle(ids)
        queue.extend((n, t, ids[k : k + count]) for k in range(0, len(ids), count))
    rng.shuffle(queue)
    assert np.array_equal(np.sort(np.concatenate([q[2] for q in queue])), np.arange(len(stats)))
    return queue


def digest(schedule):
    h = sha256()
    for s, t, items in schedule:
        h.update(np.array([s, t, len(items)], dtype="<u4").tobytes())
        h.update(items.astype("<u4").tobytes())
    return h.hexdigest()


def rate(k, steps):
    if not 1 <= k <= steps:
        raise ValueError("One-based update expected")
    n = ceil(0.03 * steps)
    return 0.0003 * (k / n if k <= n else 0.54 + 0.46 * cos(pi * (k - n) / (steps - n)))


def optimizer(model):
    p = singles.named(model)
    for k, x in model.named_parameters():
        x.requires_grad_(k in p)
    return torch.optim.AdamW(
        [
            dict(params=[v for v in p.values() if (v.ndim >= 2) == on], weight_decay=0.08 if on else 0.0)
            for on in (True, False)
        ],
        lr=0.0003,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )


def frozen(model):
    params = set(singles.named(model))
    h = sha256()
    for k, p in model.state_dict().items():
        if k not in params:
            h.update(k.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(arm, pin):
    t0 = perf_counter()
    meta, path = files(arm)
    if meta.exists() or path.exists():
        raise FileExistsError("This alignment already exists")
    binds = binding(pin, arm)
    assets = train_assets()
    archive, table, index = books.load()
    stat, _ = archive.pack(table)
    assert len(stat) == len(index) == 129440
    total = int(stat[:, 0].sum())
    plans = [buckets(stat, p) for p in range(3)]
    steps = sum(map(len, plans))
    with job(0.70) as gpu:
        assert gpu.world == 1
        begin = energy(gpu.gpus)
        torch.manual_seed(SEED)
        device = gpu.device
        views = train.add_views(device)
        writer = pen.Writer.load(WRITER, device=device)
        model = writer.model
        initial = sha256(singles.exported(model)).hexdigest()
        preserved = frozen(model)
        opt = optimizer(model)
        learnable = singles.named(model)
        count = sum(x.numel() for x in learnable.values())
        assert count == sum(x.numel() for x in model.parameters() if x.requires_grad)
        print(
            arm,
            initial,
            "rows",
            len(index),
            "actions",
            total,
            "updates",
            steps,
            "trainable",
            count,
            flush=True,
        )
        passes = []
        curve = []
        step = 0
        torch.cuda.synchronize()
        ready = perf_counter()
        for epoch, schedule in enumerate(plans):
            start = perf_counter()
            cumulative = torch.zeros(7, dtype=torch.float64, device=device)
            eligible = converted = rows = 0
            for s, t, ids in schedule:
                x, y = archive.pack(table[ids], s, t)
                changed, mask = singles.relabel(x, y)
                eligible += int(mask.sum())
                rows += len(x)
                if arm == "single":
                    y = changed
                    converted += int(mask.sum())
                step += 1
                b = train.observe(x, y, views, SEED + step, training=True)
                opt.zero_grad(set_to_none=True)
                lr = rate(step, steps)
                for g in opt.param_groups:
                    g["lr"] = lr
                loss, stats = singles.score(model, b, train.LOOKUP, mixed=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(learnable.values(), 1.0, foreach=True)
                torch._assert_async(
                    loss.isfinite() & stats.isfinite().all() & norm.isfinite(),
                    "Nonfinite policy objective",
                )
                opt.step()
                cumulative += torch.cat((stats, norm.double()[None]))
                if step % 250 == 0 or step == 1 or rows == len(index):
                    state = cumulative.tolist()
                    curve.append(
                        dict(
                            step=step,
                            pass_index=epoch,
                            lr=lr,
                            rows=rows,
                            converted=converted,
                            totals=state,
                            wall=perf_counter() - t0,
                        )
                    )
                    print(
                        step,
                        round((state[2] + state[3]) / state[0], 6),
                        round(state[5] / state[0], 5),
                        round(perf_counter() - t0, 2),
                        flush=True,
                    )
            assert (
                rows == len(index)
                and int(state[0]) == total
                and int(state[1]) == int(stat[:, 2].sum()) + converted
            )
            assert all(int(opt.state[p]["step"]) == step for p in learnable.values())
            passes.append(
                dict(
                    epoch=epoch,
                    order=digest(schedule),
                    requests=rows,
                    steps=len(schedule),
                    wall=perf_counter() - start,
                    eligible=eligible,
                    converted=converted,
                    actions=total,
                    sources=int(stat[:, 8].sum()),
                    tally=state,
                )
            )
        torch.cuda.synchronize()
        fitting = resources(ready)
        assert step == steps and len(set(p["eligible"] for p in passes)) == 1 and eligible > 0
        assert frozen(model) == preserved and all(
            torch.isfinite(z).all() for g in opt.state.values() for z in g.values()
        )
        terminal = singles.exported(model)
        assert sha256(terminal).hexdigest() != initial
        assert binds == binding(pin, arm)
        end = energy(gpu.gpus)
        cost = resources(t0)
        assert (
            not cost["swap"]
            and cost["wall_seconds"] < 10800
            and cost["allocated"] < 18 * 2**30
            and cost["cgroup_peak"] <= 16 * 2**30
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(terminal)
        tmp.replace(path)
        sig = sha(path)
        write(
            meta,
            dict(
                bindings=binds,
                assets=assets,
                compiler=archive.binary,
                base_weights=writer.spec["selected"]["weights"],
                base_parameters=model.sizes(),
                initial=initial,
                terminal=sig,
                untouched=preserved,
                file_bytes=len(terminal),
                trainable=count,
                names=list(learnable),
                updates=steps,
                passes=passes,
                totals=[
                    "actions",
                    "lifts",
                    "verb_nats",
                    "address_nats",
                    "correct_actions",
                    "correct_choices",
                    "pre_clip_norm_sum",
                ],
                curve=curve,
                fit=fitting,
                cost=cost,
                device=gpu.usage(),
                board=[begin, end],
            ),
        )
        verified(sha(meta), arm)
        print(sha(meta), sig, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
