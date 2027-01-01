"""One serial pass. Restore the preflight start and verify every scheduled ID."""

import sys
import time
import numpy as np
import torch
from safetensors.torch import save
from . import study as s, initialize, bank, batches, preflight, course
from .study import c

WEIGHTS = "writer.safetensors"
HISTORY = "pass.jsonl.gz"
STATS = (
    "nll",
    "generator_nll",
    "loss",
    "norm",
    "count",
    "correct",
    "generator_correct",
    "different",
    "copy_mass",
)
FREQUENCY = 128


def account(history, elapsed, start=0):
    a = torch.stack(history).double().cpu().numpy()
    if not np.isfinite(a).all():
        raise FloatingPointError("Nonfinite training record")
    count = int(a[:, 4].sum())
    return dict(
        first=start + 1,
        last=start + len(a),
        targets=count,
        nll=float(a[:, 4] @ a[:, 0] / count),
        generator_nll=float(a[:, 4] @ a[:, 1] / count),
        correct=int(a[:, 5].sum()),
        generator_correct=int(a[:, 6].sum()),
        max_norm=float(a[:, 3].max()),
        copy_mass=float(a[:, 8].sum() / count),
        changes=int(a[:, 7].sum()),
        elapsed=elapsed,
    )


def read_plan(pre, ix):
    order = np.fromfile(s.file(pre, batches.ORDER), dtype="<i4")
    groups = np.fromfile(s.file(pre, batches.GROUPS), dtype="<i4").reshape(-1, 4)
    for actual, expect in zip(
        (order, groups), batches.schedule(ix, pre["sizing"]["cap"]), strict=True
    ):
        assert np.array_equal(actual, expect)
    assert (
        len(groups) == pre["sizing"]["available"] and len(order) == groups[:, 0].sum()
    )
    groups = groups[: pre["sizing"]["selected"]]
    n = pre["schedule"]["rows"]
    assert n == groups[:, 0].sum()
    assert int(ix[order[:n], course.TARGET].sum()) == pre["schedule"]["targets"]
    return order[:n], groups


def records(history, plan):
    for k, (vals, g) in enumerate(
        zip(torch.stack(history).cpu().tolist(), plan.tolist(), strict=True)
    ):
        yield dict(
            update=k + 1,
            batch=g,
            lr_scale=batches.times(k, len(plan)),
            **dict(zip(STATS, vals, strict=True)),
        )


@torch.no_grad()
def evaluate(net, ix, data, cap):
    order, groups = batches.schedule(ix, cap, False)
    net.eval()
    stats = []
    for args in batches.values(ix, order, groups):
        ids, slots, steps, targets = batches.feed(data, *args)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score = net(ids, slots, steps)
            loss, base = score.nll(targets)
        plain, add = score.masses()
        yes = (add.argmax(-1) + 1) == targets
        yes_g = (plain.argmax(-1) + 1) == targets
        stats.append(
            torch.stack(
                (
                    loss,
                    base,
                    targets.ne(0).sum(),
                    yes.sum(),
                    yes_g.sum(),
                    (yes | targets.eq(0)).all(1).sum(),
                    (yes_g | targets.eq(0)).all(1).sum(),
                )
            )
        )
    a = torch.stack(stats).double().cpu().numpy()
    assert np.isfinite(a).all()
    n = int(a[:, 2].sum())
    return dict(
        rows=len(order),
        targets=n,
        mixture_nll=float(a[:, 2] @ a[:, 0] / n),
        generator_nll=float(a[:, 2] @ a[:, 1] / n),
        mixture_correct=int(a[:, 3].sum()),
        generator_correct=int(a[:, 4].sum()),
        all_mixture=int(a[:, 5].sum()),
        all_generator=int(a[:, 6].sum()),
    )


def learn(net, ix, data, order, groups):
    opt = batches.optimizer(net)
    net.train()
    history = []
    trajectory = []
    start = 0
    torch.cuda.synchronize()
    tick = time.perf_counter()
    for i, items in enumerate(batches.values(ix, order, groups)):
        values = batches.feed(data, *items)
        scale = batches.times(i, len(groups))
        history.append(batches.step(net, opt, values, scale))
        if (i + 1) % FREQUENCY == 0 or i + 1 == len(groups) or i in (0, 31):
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
            row = account(history[start:], elapsed, start)
            print(
                i + 1,
                len(groups),
                round(elapsed, 3),
                round(row["nll"], 4),
                round(row["correct"] / row["targets"], 4),
                round(row["copy_mass"], 4),
                round(row["max_norm"], 2),
                flush=True,
            )
            start = i + 1
            trajectory.append(row)
    opt.zero_grad(set_to_none=True)
    return history, trajectory, account(history, time.perf_counter() - tick)


def main(pin):
    t, b = s.begin(
        "fit",
        s.R / "fit.py",
        *preflight.BINDINGS,
        c.check(s.path("preflight"), pin),
        *[s.pretrain(n) for n in s.INHERITED],
        gpu=True,
    )
    pre = s.read("preflight", pin)
    doc = s.read("course", pre["course"])
    table = c.read(s.file(s.read("bank", doc["bank"]), bank.FILE))
    ix, data = course.open_course(doc)
    order, groups = read_plan(pre, ix)
    board = s.earlier.energy.energy()
    net = initialize.create(table)
    assert (
        preflight.signature(net) == pre["initial"]
        and initialize.describe(net) == pre["params"]
    )
    print("train", len(order), len(groups), pre["initial"], flush=True)
    history, trajectory, result = learn(net, ix, data, order, groups)
    assert result["targets"] == pre["schedule"]["targets"]
    calibration = evaluate(net, ix, data, pre["sizing"]["cap"])
    print("final", result, calibration, flush=True)
    net.cpu()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    final = preflight.signature(net)
    assert final != pre["initial"]
    files = {
        HISTORY: c.rows(s.W / HISTORY, records(history, groups)),
        WEIGHTS: c.install(s.W / WEIGHTS, lambda f: f.write(save(net.state_dict()))),
    }
    s.finish(
        "fit",
        t,
        b,
        board=board,
        preflight=pin,
        course=pre["course"],
        bank=pre["bank"],
        params=pre["params"],
        seed=s.SEED,
        initial=pre["initial"],
        terminal=final,
        schedule=pre["schedule"],
        updates=len(history),
        files=files,
        training=result,
        lr=batches.LR,
        penalty=batches.PENALTY,
        calibration=calibration,
        trajectory=trajectory,
        torch=torch.__version__,
        archive_size=(s.W / WEIGHTS).stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
