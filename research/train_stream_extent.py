"""Cross-fit entry extent at identical initial trunk, page order and optimizer."""

from __future__ import annotations
import gc
import math
import sys
import time

import numpy as np
from safetensors.torch import save_file, load_file
import torch
from torch.nn import functional as F

from research import train_stream_entries as base
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.prepare_stream_extent import OUT, LOCAL, SPLITS, REG, KIT, materials
from research.emit_stream_inline import cpu, receipt
from radial.stream_entry_extent import SHORT, Conditional
from radial.stream_entry_vision import parameters

SCHEDULE = OUT / "schedule.json"
ARMS = ("locator", "conditional", "balanced")
CODE = base.CODE + (
    "research/train_stream_extent.py",
    "radial/stream_entry_extent.py",
    "research/prepare_stream_extent.py",
    "research/stream_legend.py",
)
FIT_ALL = "deployment"


def path(k):
    if k not in (*SPLITS, FIT_ALL):
        raise ValueError("Unknown fold")
    return LOCAL / str(k)


def terminal(k):
    return OUT / f"trained-{k}.json"


def weights(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown module")
    return path(k) / (arm + ".safetensors")


def network(arm):
    if arm == "conditional":
        return Conditional()
    return base.network(arm)


def preparation(pin, prior):
    if not __debug__ or sha(REG) != pin or sha(base.SCHEDULE) != prior:
        raise ValueError("Changed teaching cohort or optimizer")
    reg = read(REG)
    original = read(base.SCHEDULE)
    assert reg["eligible"] and all(sha(p) == s for p, s in reg["scripts"].items())
    assert base.code() == original["sources"]
    assert reg["teaching"] == original["teaching"]
    inputs = materials(reg["plan"], reg["teaching"])
    return reg, original, inputs


def index(k, reg):
    f = path(k) / "training.json"
    if sha(f) != reg["each"][k]["parts"]["fit"]:
        raise ValueError("Changed fold")
    rows = read(f)
    for t, field in (("pages", "pages"), ("pairs", "headings")):
        ids = rows[t]
        assert min(ids) >= 0 and len(set(ids)) == len(ids) == sum(
            book[field] for book in reg["each"][k]["counts"]["fit"].values()
        )
    return rows


def schedule(pin, prior):
    start = time.perf_counter()
    group = cpu()
    assert not SCHEDULE.exists()
    reg, original, _ = preparation(pin, prior)
    sets = {str(k): {t: len(v) for t, v in index(k, reg).items()} for k in SPLITS}
    specs = {}
    for arm in ARMS:
        spec = original["models"]["locator" if arm == "conditional" else arm]
        torch.manual_seed(spec["seed"])
        m = network(arm)
        if arm == "conditional":
            assert parameters(m) == spec["learned"] + 645
            orig = base.network("locator")
            orig.load_state_dict(
                {name: v for name, v in m.state_dict().items() if name in orig.state_dict()}
            )
            assert base.pixels(orig) == spec["initial"]
        else:
            assert base.pixels(m) == spec["initial"]
        specs[arm] = {**spec, "learned": parameters(m), "initial": base.pixels(m)}
    assert torch.__version__ == original["version"]
    meta = dict(
        registration=pin,
        original=prior,
        models=specs,
        counts=sets,
        branch_threshold=SHORT,
        conditional_weight=1.0,
        device_fraction=0.56,
        sources={p: sha(p) for p in CODE},
        budget=receipt(group, start),
    )
    write(SCHEDULE, meta)
    print(sha(SCHEDULE), specs, meta["counts"])


def plan(pin):
    if sha(SCHEDULE) != pin:
        raise ValueError("Unexpected schedule")
    signed = read(SCHEDULE)
    assert signed["sources"] == {p: sha(p) for p in CODE}
    reg, original, inputs = preparation(signed["registration"], signed["original"])
    assert (
        signed["branch_threshold"] == SHORT
        and signed["conditional_weight"] == 1
        and torch.__version__ == original["version"]
    )
    return signed, reg, original, inputs


def tensor(f, selected, expected, device):
    if sha(f) != expected:
        raise ValueError("Damaged teacher array")
    data = np.load(f, mmap_mode="r", allow_pickle=False)
    if selected is None:
        array = data.copy()
    else:
        if (
            not selected
            or min(selected) < 0
            or max(selected) >= len(data)
            or len(selected) != len(set(selected))
        ):
            raise ValueError("Invalid training slice")
        array = data[np.array(selected, dtype=np.int64)]
    return torch.from_numpy(array).to(device)


def corpus(arm, selection, inputs, device):
    visual = arm != "balanced"
    fields = ("pages", "boxes") if visual else ("heads", "queries", "labels")
    ids = None if selection is None else selection["pages" if visual else "pairs"]
    return [tensor(KIT / (p + ".npy"), ids, inputs["files"][p + ".npy"], device) for p in fields]


def conditional_loss(m, branches, boxes):
    logits, coords, short_logit, alt = branches
    _, where, actual = base.targets(boxes)
    brief = (actual[:, :, 7] - actual[:, :, 5]) < SHORT
    pred = torch.cat([coords[:, :, :4], torch.where(brief[:, :, None], alt, coords[:, :, 4:])], dim=-1)
    unit = torch.cat(
        [m.units[:4].expand_as(alt), torch.where(brief[:, :, None], m.brief_unit, m.units[4:])], dim=-1
    )
    reg, aux = base.detect_loss(logits, pred, boxes, unit)
    entropy = F.binary_cross_entropy_with_logits(short_logit, brief.float(), reduction="none")
    choose = (entropy * where).sum() / where.sum().clamp_min(1)
    return reg + choose, torch.cat((aux, choose.detach().view(1)))


def update(m, data, step, n, arm):
    if arm != "conditional":
        return base.update(m, data, step, n, arm)
    x, c = data
    idx = torch.randint(len(x), (n,), device=x.device)
    imgs = (255 - x[idx]).float().unsqueeze(1) / 255
    aug, affine = base.degrade(imgs, (0.035, 0.022, 0.024, 0.019))
    boxes = base.rotate_boxes(c[idx], affine)
    with torch.autocast(
        device_type=x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"
    ):
        branches = m.branches(aug.contiguous(memory_format=torch.channels_last))
    return conditional_loss(m, branches, boxes)


def train(k, arm, run, selection, inputs, record, spec):
    path = weights(k, arm)
    start = time.perf_counter()
    torch.manual_seed(spec["seed"])
    model = network(arm)
    assert base.pixels(model) == spec["initial"]
    model.to(run.device)
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.to(memory_format=torch.channels_last)
    data = corpus(arm, selection, inputs, run.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=spec["rate"], weight_decay=record["decay"], fused=True
    )
    torch.set_float32_matmul_precision("high")
    trace = []
    mark = time.perf_counter()
    n = 0
    sums = torch.zeros(5 if arm == "conditional" else 4, device=run.device)
    for t in range(1, spec["steps"] + 1):
        elapsed = max(0, (t - record["warmup"]) / (spec["steps"] - record["warmup"]))
        lr = spec["rate"] * min(1, t / record["warmup"]) * (0.53 + 0.47 * math.cos(math.pi * elapsed))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss, aux = update(model, data, t, spec["batch"], arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sums[:-2] += aux
        sums[-2] += loss.detach()
        sums[-1] += norm
        n += 1
        if t == 1 or t % 250 == 0 or t == spec["steps"]:
            means = (sums / n).tolist()
            if not all(map(math.isfinite, means)):
                raise ValueError("Diverged")
            elapsed = time.perf_counter() - mark
            trace.append(
                dict(
                    step=t,
                    n=n,
                    lr=lr,
                    seconds=elapsed,
                    loss=means[-2],
                    norm=means[-1],
                    contrast_or_peak=means[0],
                    symbol_or_box=means[1],
                    branch=means[2] if arm == "conditional" else None,
                )
            )
            print(k, arm, t, round(means[-2], 6), round(elapsed, 3), flush=True)
            sums.zero_()
            n = 0
    torch.cuda.synchronize()
    seconds = time.perf_counter() - mark
    model.eval()
    save_file({name: v.detach().cpu().contiguous() for name, v in model.state_dict().items()}, str(path))
    blank = network(arm)
    blank.load_state_dict(load_file(str(path)))
    assert base.pixels(blank) == base.pixels(model)
    return dict(
        weights=sha(path),
        bytes=path.stat().st_size,
        updates=t,
        batch=spec["batch"],
        observations=len(data[0]),
        exposures=t * spec["batch"],
        train_seconds=seconds,
        elapsed=time.perf_counter() - start,
        trace=trace,
    )


def fit(k, pin, permission=None):
    start = time.perf_counter()
    host = base.check_host()
    sched, reg, record, inputs = plan(pin)
    if k == FIT_ALL:
        # authorize only with the distinct decision written after all five folds
        from research.grade_stream_extent import authorize

        authorize(pin, permission)
        selection = None
        arms = ("conditional",)
        path(k).mkdir()
    else:
        if k not in SPLITS or permission is not None:
            raise ValueError("Invalid fold")
        selection = index(k, reg)
        arms = ARMS
    assert not terminal(k).exists() and all(not weights(k, m).exists() for m in arms)
    models = {}
    with job(sched["device_fraction"]) as run:
        for a in arms:
            models[a] = train(k, a, run, selection, inputs, record, sched["models"][a])
            gc.collect()
            torch.cuda.empty_cache()
        report = dict(
            schedule=pin,
            fold=k,
            permission=permission,
            models=models,
            subset=None if selection is None else reg["each"][k]["parts"]["fit"],
            cost=base.costs(start, host),
        )
    assert sha(SCHEDULE) == pin and (selection is None or selection == index(k, reg))
    write(terminal(k), report)
    print(k, sha(terminal(k)), report["cost"], flush=True)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "schedule":
        schedule(*args)
    elif action == "fit":
        fold = args.pop(0)
        fit(fold if fold == FIT_ALL else int(fold), *args)
    else:
        raise ValueError("Expected schedule or fit")
