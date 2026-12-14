"""Match the paired reader's More schedule. Learn the normalized mass of an uncapped span."""

from __future__ import annotations
import os
from pathlib import Path
from time import perf_counter
import sys

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from radial.stream_horizon import WIDTH, RANK, FEATURES
from research import train_stream_parallel as previous
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/page-encoder/extent-free")
PRIVATE = Path(".local/stream-v1/page-encoder/extent-free")
REG = PUBLIC / "jobs.json"
FIXED = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
PLAN = "eb96f8a42ccd63103f9d317b597adbfc1018fcbd22e34fe6e45dafa229f46478"
CODE = (
    *previous.CODES,
    "research/train_stream_horizon.py",
    "radial/stream_horizon.py",
    "research/train_stream_parallel.py",
)
plan = previous.plan
earlier = previous.earlier
setup = previous.setup
prepare = previous.prepare
lesson = previous.lesson


def mass(values, head, sizes, starts, ends):
    """Compute the union mass at a padded set of absolute, inclusive boundaries.

    starts and ends use -1 for padding. Invalid pads get a finite dummy target
    at the last legal symbol, so no logsoftmax sees an empty row. Repeated
    starts are allowed with different right ends. Exact duplicates are invalid.
    """
    if values.ndim != 3 or values.size(2) != FEATURES or head.shape != (WIDTH,):
        raise ValueError("Unexpected endpoint features")
    b, t, _ = values.shape
    if (
        starts.ndim != 2
        or starts.shape != ends.shape
        or starts.size(0) != b
        or not starts.size(1)
        or sizes.shape != (b, 2)
    ):
        raise ValueError("Need a nonempty set of answers for each question")
    keep = starts >= 0
    lo = sizes[:, :1]
    stop = sizes.sum(1, keepdim=True)
    used = (lo <= starts) & (starts <= ends) & (ends < stop)
    pad = (starts == -1) & (ends == -1)
    ranked = starts * t + ends
    check = (
        keep.any(1).all()
        & ((lo > 0) & (lo < stop) & (stop <= t)).all()
        & (used | pad).all()
        & ((~keep[:, 1:]) | (keep[:, :-1] & (ranked[:, 1:] > ranked[:, :-1]))).all()
    )
    torch._assert_async(check, "Need unique ordered targets followed by padding")
    left = torch.where(keep, starts, stop - 1).long()
    right = torch.where(keep, ends, stop - 1).long()
    a, z, u, v = values.split((1, 1, RANK, RANK), -1)
    positions = torch.arange(t, device=values.device)[None]
    valid = (positions >= lo) & (positions < stop)
    precision = torch.float64 if values.dtype == torch.float64 else torch.float32
    start_log = F.log_softmax(a[:, :, 0].to(precision).masked_fill(~valid, -torch.inf), dim=-1)
    u = u.gather(1, left[:, :, None].expand(-1, -1, RANK))
    dot = (u @ v.transpose(1, 2)).to(precision) * (RANK**-0.5)
    offset = positions[:, None] - left[..., None]
    legal = (offset >= 0) & valid[:, None]
    prior = head.to(precision)
    if t > WIDTH:
        d = torch.arange(WIDTH + 1, t + 1, dtype=precision, device=values.device)
        prior = torch.cat((prior, prior[-1] + (WIDTH / d).log()))
    logits = dot + z[:, :, 0].to(precision)[:, None] + prior[offset.clamp_min(0)]
    end_log = F.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=-1)
    each = start_log.gather(1, left) + end_log.gather(2, right[..., None]).squeeze(-1)
    return each.masked_fill(~keep, -torch.inf).logsumexp(1), start_log


def objective(model, page, bank, labels, pairs):
    values = model.ends(model.states(page, bank))
    left = labels // WIDTH
    right = torch.where(labels >= 0, left + labels % WIDTH, -1)
    prob, a = mass(values, model.length, page.sizes, left, right)
    nll = -prob
    loss = nll.mean()
    with torch.no_grad():
        b = len(values)
        if pairs:
            torch._assert_async((labels[0::2] == labels[1::2]).all(), "Unaligned editions")
        correct = (a.argmax(-1, keepdim=True) == left).any(1)
        stats = [
            loss,
            loss.new_tensor(b),
            correct.sum(),
            nll.sum(),
            loss.new_tensor(b // 2 if pairs else 0),
            (labels >= 0).sum(),
            loss.new_tensor(left.numel() * a.size(1)),
            loss.new_tensor(b * a.size(1)),
        ]
        return loss, torch.stack(stats).detach().double()


def update(arm, model, opt, sources, i, cuda=True):
    order, english, chinese = sources
    group, n, _, new = order[i - 1]
    pairs = group != "en"
    table = chinese if pairs else english
    batch = previous.interleave(new) if pairs else new
    page, labels = table.get(n, batch)

    def forward(part):
        assert part == 0 and arm == "conditional"
        return objective(model, page, table.bank, labels, pairs)

    return lesson.update(model, opt, "find", i, len(order), forward, cuda=cuda)


def measured(acc, steps):
    loss, n, starts, nll, pairs, valid, count, size, norm = acc.tolist()
    return dict(
        mean_loss=loss / steps,
        questions=int(n),
        start_exact=starts / n,
        nll=nll / n,
        pairs=int(pairs),
        sites=int(valid),
        end_cells=int(count),
        start_cells=int(size),
        mean_gradient=norm / steps,
    )


def manifest(compiled):
    if not __debug__ or sha(previous.REG) != FIXED or sha(PUBLIC / "design.md") != PLAN:
        raise ValueError("Changed comparison or control")
    ctrl = previous.manifest(compiled)
    assert read(previous.REG) == ctrl
    assert ctrl["parameters"] == 381666 and ctrl["total"]["steps"] == 14830
    return dict(
        plan=PLAN,
        control=FIXED,
        compiled=compiled,
        earlier=ctrl["earlier"],
        parameters=ctrl["parameters"],
        total=ctrl["total"],
        arm="conditional",
        rate=previous.RATE,
        seed=plan.SEED,
        code={f: sha(f) for f in CODE},
    )


def register(pin):
    if REG.exists() or pin != FIXED:
        raise ValueError("Require the original registration")
    previous.data.cpu()
    meta = manifest(read(previous.REG)["compiled"])
    write(REG, meta)
    print("registered", sha(REG), meta["parameters"])


def paths(arm):
    if arm != "conditional":
        raise ValueError("Unexpected condition")
    return PUBLIC / "fit.json", PRIVATE / arm


def guard(start):
    cost = earlier.guard(start)
    if (
        cost["wall_seconds"] >= 3600
        or cost["cgroup_peak"] > 14 * 2**30
        or cost["allocated"] >= 18 * 2**30
    ):
        raise RuntimeError("Resource limit")
    return cost


def fit(pin, startpin, arm):
    start = perf_counter()
    target, root = paths(arm)
    if not __debug__ or target.exists() or not pin or sha(REG) != pin:
        raise ValueError("Need published registration, one fit per condition")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = energy(owner.gpus)
        meta = read(REG)
        assert meta == manifest(meta["compiled"])
        evidence = earlier.document("find", "shift", startpin, meta["earlier"], sha(earlier.ADMISSION))
        net = Reader.load("shift", startpin, device=owner.device).layer
        initial = earlier.signature(net)
        assert initial == evidence["final"]
        assert net.dimensions()["total"] == meta["parameters"]
        opt = setup(net, owner.device)
        tags = dict(
            registration=pin,
            ancestor=startpin,
            arm=arm,
            initial=initial,
            parameters=meta["parameters"],
            torch=str(torch.__version__),
            total=meta["total"]["steps"],
        )
        sources = prepare(read(plan.REPORT), owner.device)
        if root.exists():
            state = earlier.resume(root, net, opt, tags)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, history=[], runs=[])
        before = i = state["step"]
        session = dict(start=i, invocation=os.environ["INVOCATION_ID"], energy=entry)
        state["runs"].append(session)
        torch.cuda.synchronize()
        begin = since = perf_counter()
        acc = None
        for i in range(before + 1, tags["total"] + 1):
            val = update(arm, net, opt, sources, i)
            acc = val if acc is None else acc + val
            if i % 128 and i != tags["total"]:
                continue
            summary = measured(acc, i - before)
            moment = perf_counter()
            now = guard(start)
            session.update(step=i, seconds=moment - begin, resources=now)
            row = dict(begin=before, step=i, seconds=moment - since, **summary)
            state["history"].append(row)
            state["step"] = i
            print(
                arm,
                i,
                round(summary["nll"], 5),
                round(summary["start_exact"], 5),
                round(moment - since, 3),
                now["allocated"],
                flush=True,
            )
            if not i % 1024 or i == tags["total"]:
                earlier.save(root, net, opt, state)
            write(root / "progress.json", dict(step=i, record=row, job=tags))
            acc = None
            since = moment
            before = i
        terminal = read(root / "cursor.json")
        history = state["history"]
        assert history[0]["begin"] == 0 and i == terminal["step"] == tags["total"] == history[-1]["step"]
        assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
        assert sum(x["questions"] for x in history) == meta["total"]["presentations"]
        assert 2 * sum(x["pairs"] for x in history) == meta["total"]["new"] + meta["total"]["cmrc"]
        final = earlier.signature(net)
        assert final == terminal["tensors"] != initial
        file = root / "weights.safetensors"
        if not file.exists():
            save_file(earlier.weights(net), str(file))
        restored = Selector("shift")
        restored.load_state_dict(load_file(str(file)), strict=True)
        assert earlier.signature(restored) == final
        write(root / "history.json", history)
        record = dict(
            **tags,
            steps=i,
            final=final,
            file=str(file),
            weights=sha(file),
            bytes=file.stat().st_size,
            recovery=sha(root / "cursor.json"),
            checkpoint=terminal["checkpoint"],
            history=history,
            progress=sha(root / "history.json"),
            runs=state["runs"],
            train_seconds=sum(h["seconds"] for h in history),
            last_energy=energy(owner.gpus),
            cost=guard(start),
        )
        write(target, record)
        print("fit", arm, sha(target), record["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
