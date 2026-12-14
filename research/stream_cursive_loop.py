"""Matched motions for the reciprocal optical writer and its untied control."""

from __future__ import annotations
import torch

from research import schedule_stream_visible as sched
from research import stream_visible_loop as prior
from research import stream_cursive_lesson as learn
from research.stream_legend import sha, read

PUBLIC = sched.data.PUBLIC / "reciprocal"
PRIVATE = sched.data.HERE / "reciprocal"
REG = "b00e29ec3b8135810b6a092dc5190ee80348bc374e66e265ff61660fc66ba16e"
BATCHES = "4619d61d29ed504cf365a56c574afeb9ad91527126a8f8a955f0f192c4dc236d"
BASELINE = "69a7c4e354d030ab1a55e8708b38796a20953ca568553bb2a6fdfc4bd3c0020a"
REPLAY = "08c0555724a85fb6fd2777ead5ed69c8c51e89c92ccb45f6d9c495a4214ba070"
BASE = dict(page=0.0002, decoder=0.0006)
PERIOD = prior.PERIOD
BACKUP = prior.BACKUP
DELTA = prior.DELTA
check = prior.check
cost = prior.cost
STAGES = sched.STAGES
SECONDS = 4 * 3600
ARMS = learn.model.ARMS


def seal(sheet_pin):
    if sha(PUBLIC / "design.md") != REG:
        raise ValueError("Different optical registration")
    baseline = sched.data.PUBLIC / "schedule.json"
    if (
        sha(baseline) != BASELINE
        or read(baseline)["batches"] != BATCHES
        or read(baseline)["replay"] != REPLAY
    ):
        raise ValueError("Use the original action schedule")
    sched.seal(BATCHES)
    actual = learn.pretrain.document(
        "paint", "shift", sheet_pin, learn.SHIFT, sha(learn.pretrain.ADMISSION)
    )
    if actual["steps"] != 16384:
        raise ValueError("Expected terminal page pretraining")


def rates(n, updates):
    scale = prior.rates(n, updates)["decoder"] / prior.BASE["decoder"]
    return {k: v * scale for k, v in BASE.items()}


def sources():
    return {
        **prior.sources(),
        **{
            key: sha(key)
            for key in (
                "radial/stream_glance.py",
                "radial/stream_cursive.py",
                "research/train_stream_glance.py",
                "research/train_stream_visible.py",
                "research/stream_cursive_loop.py",
                "research/stream_cursive_lesson.py",
                "research/measure_stream_cursive.py",
                "research/train_stream_cursive.py",
                "research/stream_visible_training.py",
                "research/stream_visible_loop.py",
            )
        },
    }


class Materials(prior.Materials):
    @classmethod
    def load(cls, owner, arm, sheet_pin, shared=None):
        if shared is None:
            raw = sched.Archive()
            atlas = learn.add_views(owner.device)
        else:
            raw = shared.raw
            atlas = shared.atlas
        writer, interpreter, weights = learn.initialize(arm, sheet_pin, REPLAY, owner.device)
        opt = learn.ordinary.optimizer(writer, True)
        model = owner.distribute(writer, broadcast_buffers=False)
        return cls(owner, raw, atlas, writer, interpreter, model, opt, weights)


sample = prior.sample
scored = learn.objective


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


def accumulated(owner, tally, records):
    view = owner.sum(tally)
    report = learn.summary(view[1:-1])
    expected = records.describe()
    check(report, expected)
    report["loss"] = view[0].item() / expected["actions"]
    report["clip_before"] = view[-1].item() / len(records.batch)
    return report
