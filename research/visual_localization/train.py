"""Single-device learning after closing all visual measurements.

No validation or diagnostic images, answers or word transcripts are inputs.
"""

from __future__ import annotations

from hashlib import sha256
import math
import os
import sys
from time import perf_counter

from safetensors.torch import save_file, load_file
import torch

from equisymbol import ink_pointer as ink
from . import population as p, batches as b, collect as c, sources

TRIAL = p.PUB / "update-check.json"
CODE = (
    "equisymbol/ink_pointer.py",
    "research/visual_localization/train.py",
    "research/visual_localization/batches.py",
)
LEARN = ("geometry", "visual", "predictive")
RATE = 0.00035
KEEP_BYTES = 8 << 30


def paths(arm):
    if arm not in LEARN:
        raise ValueError("Unknown model")
    return p.PUB / (arm + ".json"), p.LOCAL / (arm + ".safetensors")


def bind(projection):
    return dict(
        projection=projection,
        method=c.METHOD,
        code={f: p.sha(f) for f in CODE},
        seed=b.SEED,
        passes=b.PASSES,
        limit=b.TARGET,
        cap=b.CAP,
        rate=RATE,
        torch=torch.__version__,
    )


def digest(state):
    h = sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rate(step, total):
    warm = total * 0.05
    ratio = (step - warm) / (total - warm)
    return RATE * (
        step / warm if step < warm else 0.55 + 0.45 * math.cos(math.pi * ratio)
    )


def initialize(arm, device):
    torch.manual_seed(b.SEED)
    net = ink.Pointer(arm).to(device)
    torch.manual_seed(b.SEED)
    first = digest(
        {k: w for k, w in net.state_dict().items() if not k.startswith("predictor.")}
    )
    op = torch.optim.AdamW(
        [
            dict(
                params=[p for p in net.parameters() if p.ndim >= 2], weight_decay=0.02
            ),
            dict(params=[p for p in net.parameters() if p.ndim < 2], weight_decay=0.0),
        ],
        lr=RATE,
        betas=(0.9, 0.98),
        fused=device.type == "cuda",
    )
    return net, op, first


def update(net, op, inputs, step, total, mean_batch):
    r, labels = inputs
    lr = rate(step, total)
    for group in op.param_groups:
        group["lr"] = lr
    op.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=r.valid.device.type, dtype=torch.bfloat16, enabled=r.valid.is_cuda
    ):
        scores = net(r)
    obj, main, aux = b.loss(scores, labels)
    (obj.sum() / mean_batch).backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    op.step()
    with torch.no_grad():
        counts = b.stats(scores, labels).sum(0)
        return torch.stack([obj.sum(), main.sum(), aux.sum(), norm, *counts])


def summarize(log, n, arm):
    assert log.ndim == 2 and len(log) > 0 and n > 0
    if not torch.isfinite(log).all().item():
        raise FloatingPointError("Training diverged")
    sums = log.double().sum(0).tolist()
    views = ("layout",) if arm == "geometry" else c.t.MODES
    return dict(
        questions=n,
        updates=len(log),
        objective=sums[0] / n,
        span=sums[1] / n,
        prediction=sums[2] / n,
        peak_norm=log[:, 3].max().item(),
        hits={k: int(v) for k, v in zip(views, sums[4:], strict=True)},
    )


def batch_plan(groups):
    course = list(b.course(groups))
    updates = sum(len(z) for _, _, z in course)
    observed = sum(len(ids) for _, _, z in course for _, ids in z)
    assert observed == b.PASSES * sum(sources.size(g)["paired_queries"] for g in groups)
    return course, dict(
        digest=p.digest(course),
        mean=observed / updates,
        updates=updates,
        passes=b.PASSES,
        questions=observed,
    )


def limits(course):
    rows = [
        (i, n, ids) for epoch, i, batches in course if not epoch for n, ids in batches
    ]
    stress = [
        max(rows, key=fn)
        for fn in (
            lambda x: x[1],
            lambda x: x[1] ** 2 * len(x[2]),
            lambda x: x[1] * len(x[2]),
            lambda x: len(x[2]),
        )
    ]
    picks = rows[:4]
    for batch in stress:
        if batch not in picks:
            picks.append(batch)
    return picks


class Blocks:
    """Bind each read and retain a bounded working set on the chosen device."""

    def __init__(self, groups, arm, device):
        self.groups = groups
        self.arm = arm
        self.device = device
        self.used = 0
        self.loaded = {}
        self.indices = {}
        self.reads = 0
        self.verified = {}
        self.wall = 0.0

    def table(self, i):
        if i in self.loaded:
            return self.loaded[i]
        t0 = perf_counter()
        if i not in self.indices:
            self.indices[i] = b.index(self.groups[i]).to(self.device)
        fields = None
        if self.arm != "geometry":
            doc, file = c.path(i)
            stat = file.stat()
            identity = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_ctime_ns,
                stat.st_mtime_ns,
            )
            if i not in self.verified:
                if p.sha(file) != p.read(doc)["result"]["sha256"]:
                    raise ValueError("Damaged features")
                self.verified[i] = identity
            elif self.verified[i] != identity:
                raise ValueError("Training file changed")
            fields = load_file(file, device=str(self.device))
            assert {k: tuple(v.shape) for k, v in fields.items()} == c.tiles(
                self.groups[i]
            )
            assert all(v.dtype == torch.uint8 for v in fields.values())
            self.reads += 1
        current = b.Table(self.indices[i], fields)
        size = 0 if fields is None else sum(v.numel() for v in fields.values())
        if self.used + size <= KEEP_BYTES:
            self.used += size
            self.loaded[i] = current
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.wall += perf_counter() - t0
        return current


def check_update(groups, course, plan, device, arm):
    table = Blocks(groups, arm, device)
    net, op, init = initialize(arm, device)
    rows = []
    lens = []
    for k, (i, n, ids) in enumerate(limits(course)):
        measured = table.table(i).batch(n, ids)
        result = update(net, op, measured, k + 1, plan["updates"], plan["mean"])
        rows.append(result)
        assert all(x.grad is not None for x in net.parameters())
        lens.append([n, len(ids)])
    end = digest(
        {k: w for k, w in net.state_dict().items() if not k.startswith("predictor.")}
    )
    assert init != end
    return dict(
        arm=arm,
        initial=init,
        terminal=end,
        batches=lens,
        parameters=sum(w.numel() for w in net.parameters()),
        result=summarize(torch.stack(rows), sum(n for _, n in lens), arm),
        features=table.wall,
    )


def trial(groups, course, plan, device):
    rows = {}
    for arm in LEARN:
        row = check_update(groups, course, plan, device, arm)
        rows[arm] = row
        print("reset", arm, row["parameters"], row["result"], flush=True)
        torch.cuda.empty_cache()
    assert rows["visual"]["initial"] == rows["predictive"]["initial"]
    return rows


def verification(pin, base):
    if not pin or p.sha(TRIAL) != pin:
        raise ValueError("Need external update trial")
    trial = p.read(TRIAL)
    if (
        trial["binding"] != base
        or trial["trial"] is not None
        or set(trial["result"]) != set(LEARN)
    ):
        raise ValueError("Training trial discrepancy")
    return trial


@torch.inference_mode()
def final_checkpoint(net, file, probe, device):
    net.eval()
    before = net(probe).spans
    tmp = file.with_suffix(".writing")
    state = net.state_dict()
    save_file(state, tmp)
    os.replace(tmp, file)
    # Construct ordinary parameters on both sides of the round trip.
    with torch.inference_mode(False):
        copy = ink.Pointer(net.arm).to(device).eval()
    copy.load_state_dict(load_file(file, device=str(device)), strict=True)
    assert digest(copy.state_dict()) == digest(state)
    after = copy(probe).spans
    assert (
        torch.equal(before, after) and torch.isfinite(after.amax((-2, -1))).all().item()
    )
    assert all(torch.isfinite(x).all().item() for x in copy.parameters())
    return dict(
        sha256=p.sha(file),
        bytes=file.stat().st_size,
        state=digest(state),
        parameters=sum(x.numel() for x in net.parameters()),
        reloaded=len(probe.geometry),
    )


def train(groups, course, plan, device, arm, check, start):
    file = paths(arm)[1]
    net, op, init = initialize(arm, device)
    if check["initial"] != init:
        raise ValueError("Initialization drift")
    blocks = Blocks(groups, arm, device)
    log = []
    ledger = []
    epoch_rows = []
    n = completed = 0
    for epoch, i, batches in course:
        table = blocks.table(i)
        for length, ids in batches:
            completed += 1
            log.append(
                update(
                    net,
                    op,
                    table.batch(length, ids),
                    completed,
                    plan["updates"],
                    plan["mean"],
                )
            )
        steps = torch.stack(log)
        count = sum(len(ids) for _, ids in batches)
        stats = summarize(steps, count, arm)
        log.clear()
        epoch_rows.append(steps)
        n += count
        cost = c.resources(start)
        c.ensure(cost)
        print(
            "training",
            arm,
            epoch,
            i,
            completed,
            round(stats["span"], 4),
            stats["hits"],
            count,
            round(cost["wall_seconds"], 2),
            cost["allocated"],
            flush=True,
        )
        if len(epoch_rows) == len(groups):
            assert n == 32276
            summary = summarize(torch.cat(epoch_rows), n, arm)
            ledger.append(summary)
            print("pass", epoch + 1, summary, flush=True)
            epoch_rows.clear()
            n = 0
        del table
    assert completed == plan["updates"] and len(ledger) == b.PASSES and not epoch_rows
    if arm != "geometry":
        assert len(blocks.verified) == len(groups)
    probe = blocks.table(0).batch(
        max(len(r["boxes"]) for r in groups[0][:4]), [0, 1, 2, 3]
    )[0]
    checkpoint = final_checkpoint(net, file, probe, device)
    assert checkpoint["parameters"] == check["parameters"]
    return dict(
        arm=arm,
        initial=init,
        checkpoint=checkpoint,
        completed=completed,
        epochs=ledger,
        loads=blocks.reads,
        io_seconds=blocks.wall,
        retained=blocks.used,
    )


def main(stage, *args):
    start = perf_counter()
    os.umask(0o077)
    p.bounds(20, True)
    if stage == "trial":
        (projection,) = args
        external = None
        out = TRIAL
    elif stage == "fit":
        arm, projection, external = args
        out, f = paths(arm)
        if f.exists():
            raise FileExistsError(f)
    else:
        raise ValueError("Training stage")
    if out.exists():
        raise FileExistsError(out)
    release = c.load_projection(projection)
    base = bind(projection)
    groups, diag, addresses = sources.verify(c.SOURCE)
    del diag, addresses
    course, plan = batch_plan(groups)
    assert release["summary"]["queries"] * b.PASSES == plan["questions"]
    if external:
        check = verification(external, base)
        assert check["plan"] == plan
    with c.job(0.77) as run:
        assert run.world == 1
        before = c.energy(run.gpus)
        if stage == "trial":
            result = trial(groups, course, plan, run.device)
        else:
            result = train(
                groups, course, plan, run.device, arm, check["result"][arm], start
            )
        torch.cuda.synchronize()
        after = c.energy(run.gpus)
        cost = c.resources(start)
        c.ensure(cost)
    p.write(
        out,
        dict(
            binding=base,
            trial=external,
            plan=plan,
            result=result,
            cost=cost,
            before=before,
            after=after,
        ),
    )
    print("terminal", p.sha(out), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
