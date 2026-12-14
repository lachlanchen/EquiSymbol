"""Finite-picture training for the same response instructions and exposure batches."""

from __future__ import annotations

import torch
from safetensors.torch import load_file

from radial import stream_whole_ink as ink, stream_visible_reply as pen
from research import pack_stream_draws as prints, stream_cursive_loop as tied
from research.stream_legend import sha
from research.schedule_stream_visible import Archive

old = tied.learn.ordinary
rates = tied.rates
NAMES = (
    "valid",
    "gates",
    "selections",
    "intervals",
    "labels",
    "supported",
    "first",
    "path",
    "closes",
    "stopped",
    "complete",
    "examples",
    "gate_nats",
    "lift_nats",
    "image_nats",
    "glyphs",
    "matched",
    "path_and_gate",
)


def sources():
    return {
        **tied.sources(),
        **{
            key: sha(key)
            for key in (
                "radial/stream_whole_ink.py",
                "research/collect_stream_draws.py",
                "research/pack_stream_draws.py",
                "research/stream_whole_lesson.py",
                "research/measure_stream_whole_ink.py",
                "research/train_stream_whole_ink.py",
            )
        },
    }


def expected(labels, digits, drawn):
    """Teacher-only projection. The generator never sees Unicode values."""
    a, b, c = digits.unbind(-1)
    address = (a * 96 + b) * 64 + c
    code = (address + 2048 * (address >= 0xD800)).masked_fill(~drawn, 0)
    ids = labels[code].long()
    return ids.masked_fill(~drawn, 0)


def seal(page, pictures):
    if sha(ink.DOC / "design.md") != ink.PLAN:
        raise ValueError("Changed experiment")
    tied.seal(page)
    record = prints.open_seal(pictures)
    prints.count.restore(record["source"])
    return record


class Materials(tied.Materials):
    @classmethod
    def load(cls, owner, page, pictures):
        pretrain = tied.learn.pretrain
        doc = pretrain.document("paint", "shift", page, tied.learn.SHIFT, sha(pretrain.ADMISSION))
        stamps = ink.read_pictures(pictures)
        record = prints.open_seal(pictures)
        table = load_file(str(prints.TABLE))["labels"]
        if table.min() < -1 or table.max() >= len(stamps):
            raise ValueError("Invalid training table")
        raw = Archive()
        views = old.add_views(owner.device)
        fields = {k[6:]: v for k, v in load_file(doc["file"]).items() if k.startswith("field.")}
        torch.manual_seed(tied.learn.model.SEED)
        writer = ink.Writer(stamps, initial=fields).train().to(owner.device)
        assert writer.sizes()["total"] == 544774
        weights = dict(pretraining=doc["weights"], pictures=record["atlas"], targets=record["teacher"])
        opt = old.optimizer(writer, True)
        net = owner.distribute(writer, broadcast_buffers=False)
        return cls(owner, raw, views, writer, table.to(owner.device), net, opt, weights)


def objective(writer, labels, batch, *, training):
    note = batch.event
    good = note != pen.IGNORE
    draw = note == pen.DRAW
    lift = note == pen.LIFT
    ids = expected(labels, batch.digits, draw)
    if training:
        torch._assert_async((ids >= 0).all(), "Missing a training picture")
    include = draw & (ids >= 0)
    gate, start, stop, (nll, root, exact) = writer(
        batch.pixels[..., 128:], batch.roles, batch.history, batch.first, ids.clamp_min(0)
    )
    act = old.cross(gate, note.masked_fill(~good, 0)) * good
    addr = (old.cross(start, batch.first) + old.cross(stop, batch.last)) * lift
    cost = act * torch.where((note == pen.FIND) | (note == pen.BREAK), old.LOOKUP, 1.0) + old.LIFT * addr
    loss = (cost + include * nll).sum()
    with torch.no_grad():
        choose = (gate.argmax(-1) == note) & good
        both = lift & (start.argmax(-1) == batch.first) & (stop.argmax(-1) == batch.last)
        hit = choose & (~lift | both) & (~draw | (include & exact))
        display = draw.long() + lift * (batch.last - batch.first + 1)
        nonempty = good.any(1)
        halt = note == pen.HALT
        stats = (
            good.sum(),
            choose.sum(),
            lift.sum(),
            both.sum(),
            draw.sum(),
            include.sum(),
            (root & include).sum(),
            (exact & include).sum(),
            halt.sum(),
            (halt & choose).sum(),
            ((hit | ~good).all(1) & nonempty).sum(),
            nonempty.sum(),
            act.sum(),
            addr.sum(),
            (nll * include).sum(),
            display.sum(),
            hit.sum(),
            (hit & draw).sum(),
        )
        assert len(stats) == len(NAMES)
        return loss, torch.stack([x.double() for x in stats])


def gradient(m, rows, k, n, lr, *, amp=True):
    job = m.owner
    count = float(rows.batch[k]["active"])
    if not count or job.world not in (1, 2):
        raise ValueError("Invalid batch or world size")
    for group in m.optimizer.param_groups:
        group["lr"] = lr[group["kind"]]
    m.optimizer.zero_grad(set_to_none=True)
    result = None
    for lane in range(job.rank, 2, job.world):
        batch = tied.sample(rows, k, n, "fit", lane, m, True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, part = objective(m.model, m.interpreter, batch, training=True)
        (loss * (job.world / count)).backward()
        log = torch.cat([loss.detach().double()[None], part])
        result = log if result is None else result + log
    return result


def step(m, rows, k, n, total):
    log = gradient(m, rows, k, n, rates(n, total))
    norm = torch.nn.utils.clip_grad_norm_(m.writer.parameters(), 1.0, foreach=True)
    torch._assert_async(torch.isfinite(norm) & log.isfinite().all(), "Nonfinite optimizer update")
    m.optimizer.step()
    return torch.cat((log, norm.double()[None] / m.owner.world))


def summary(values, rows, *, training):
    goal = rows.describe()
    if training:
        measurements = values[1:-1]
    else:
        measurements = values
    t = dict(zip(NAMES, measurements.detach().cpu().tolist(), strict=True))
    out = dict(observations=t)
    tied.check(out, goal)
    if training and t["supported"] != t["labels"]:
        raise ValueError("Incomplete draw support during training")
    for field, hit, possible in (
        ("agreement", "matched", "valid"),
        ("all", "complete", "examples"),
        ("gate", "gates", "valid"),
        ("first", "first", "labels"),
        ("path", "path", "labels"),
        ("address", "intervals", "selections"),
        ("end", "stopped", "closes"),
        ("covered_draw_nats", "image_nats", "supported"),
    ):
        out[field] = t[hit] / t[possible] if t[possible] else None
    out["excluded"] = t["labels"] - t["supported"]
    if training:
        out["loss"] = float(values[0]) / goal["actions"]
        out["clip_before"] = float(values[-1]) / len(rows.batch)
    return out


@torch.inference_mode()
def monitor(m, dev):
    m.writer.eval()
    tally = torch.zeros(len(NAMES), dtype=torch.float64, device=m.owner.device)
    for k in range(len(dev.batch)):
        for lane in range(m.owner.rank, 2, m.owner.world):
            batch = tied.sample(dev, k, k, "dev", lane, m, False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, stats = objective(m.writer, m.interpreter, batch, training=False)
            tally += stats
    m.writer.train()
    return summary(m.owner.sum(tally), dev, training=False)
