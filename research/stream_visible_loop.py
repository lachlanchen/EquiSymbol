"""Work shared by sizing, learning and full monitoring with teacher history."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, ceil
import numpy as np
import torch

from research import schedule_stream_visible as sched
from research import stream_visible_training as learn
from research.stream_legend import sha
from research.stream_foreign_features import resources

BASE = dict(page=0.0001, paint=0.00008, decoder=0.00050)
PERIOD = 128
BACKUP = 2048
DELTA = 10**7


def rates(n, updates):
    if not 1 <= n <= updates:
        raise ValueError("Invalid update number")
    warm = max(1, ceil(0.03 * updates))
    y = n / warm if n <= warm else 0.54 + 0.46 * cos(pi * (n - warm) / (updates - warm))
    return {k: v * y for k, v in BASE.items()}


def sources():
    return {
        f: sha(f)
        for f in (
            "research/measure_stream_visible.py",
            "research/stream_visible_loop.py",
            "research/stream_visible_training.py",
            "research/schedule_stream_visible.py",
            "research/stream_runtime.py",
            "research/stream_foreign_features.py",
            "research/train_stream_corpus.py",
            "radial/stream_page_fill.py",
            "radial/stream_visible_reply.py",
            "radial/stream_visual_encoder.py",
            "radial/stream_scalar.py",
            "research/train_stream_pages.py",
            "research/stream_legend.py",
        )
    }


def cost(owner, start):
    x = resources(start)
    if x["allocated"] > 19 * 2**30 or x["cgroup_peak"] > 18 * 2**30 or x["swap"]:
        raise ArithmeticError("Exceeded the resource budget")
    return owner.objects(x)


@dataclass
class Materials:
    owner: object
    raw: object
    atlas: object
    writer: object
    interpreter: object
    model: object
    optimizer: object
    weights: str

    @classmethod
    def load(cls, owner, replay):
        torch.manual_seed(sched.SEED)
        archive = sched.Archive()
        views = learn.add_views(owner.device)
        model, readout, weights = learn.make(replay, owner.device)
        opt = learn.optimizer(model, True)
        actor = owner.distribute(model, broadcast_buffers=False)
        return cls(owner, archive, views, model, readout, actor, opt, weights)


def sample(records, step, n, split, lane, m, training):
    x, y = m.raw.pack(records, step, lane, split)
    # Lane seed is independent of how many workers execute the update.
    seed = sched.SEED + 2 * n + lane + (0 if training else DELTA)
    return learn.observe(x, y, m.atlas, seed, training=training)


def scored(model, interpreter, batch):
    """Exclude fully masked padding from whole-response denominators and hits.

    The row objective counts a vacuous all-correct sequence in an empty row.
    Odd final batches add such a row only for parallel shape equality. It has
    zero active positions and already contributes zero loss and gradient.
    """
    loss, report = learn.objective(model, interpreter, batch)
    empty = (batch.event == sched.plan.IGNORE).all(1).sum()
    for field in ("complete", "examples"):
        report[learn.NAMES.index(field)] -= empty
    return loss, report


def gradients(m, records, k, number, lr, *, amp=True):
    """Mean over the actual actions on both cards. DDP averages over ranks."""
    job = m.owner
    count = float(records.batch[k]["active"])
    if not count or job.world not in (1, 2):
        raise ValueError("Empty update or unsupported parallelism")
    for group in m.optimizer.param_groups:
        group["lr"] = lr[group["kind"]]
    m.optimizer.zero_grad(set_to_none=True)
    tally = None
    for lane in range(job.rank, 2, job.world):
        batch = sample(records, k, number, "fit", lane, m, True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, part = scored(m.model, m.interpreter, batch)
        (loss * (job.world / count)).backward()
        report = torch.cat([loss.detach().double()[None], part])
        tally = report if tally is None else tally + report
    return tally


def update(m, records, k, number, lr, *, amp=True):
    tally = gradients(m, records, k, number, lr, amp=amp)
    norm = torch.nn.utils.clip_grad_norm_(m.writer.parameters(), 1.0, foreach=True)
    torch._assert_async(torch.isfinite(norm) & tally.isfinite().all(), "Nonfinite update")
    m.optimizer.step()
    return torch.cat((tally, norm.double()[None] / m.owner.world))


@torch.inference_mode()
def monitor(m, dev):
    m.writer.eval()
    tallies = torch.zeros(len(learn.NAMES), dtype=torch.float64, device=m.owner.device)
    for k in range(len(dev.batch)):
        for lane in range(m.owner.rank, 2, m.owner.world):
            batch = sample(dev, k, k, "dev", lane, m, False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, stat = scored(m.writer, m.interpreter, batch)
            tallies += stat
    m.writer.train()
    data = learn.summary(m.owner.sum(tallies))
    check(data, dev.describe())
    return data


def check(report, logged):
    o = report["observations"]
    if (
        not all(np.isfinite(v) for v in o.values())
        or o["valid"] != logged["actions"]
        or o["examples"] != logged["requests"]
    ):
        raise ArithmeticError("Unaccounted training actions")
    events = o["valid"] - o["labels"] - o["selections"]
    if events + o["glyphs"] != logged["outputs"] or o["closes"] != o["examples"]:
        raise ArithmeticError("Response positions do not expand to the original targets")


def accumulated(owner, tally, records):
    view = owner.sum(tally)
    report = learn.summary(view[1:-1])
    expected = records.describe()
    check(report, expected)
    report["loss"] = view[0].item() / expected["actions"]
    report["clip_before"] = view[-1].item() / len(records.batch)
    return report
