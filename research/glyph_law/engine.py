"""The same two logical halves, image-valued feedback and actions for each arm."""

from math import ceil, cos, pi
from dataclasses import dataclass

from safetensors.torch import load_file
import numpy as np
import torch
from research.stream_legend import read, sha
from research import stream_visible_loop as loop, stream_visible_training as learn
from research.stream_foreign_features import resources
from research.glyph_law import inputs as src
from research.glyph_law.inputs import sched

SOURCE = "83d3f27ec055860326154d7604ccd778347d530f955779e677f3b4a5439dd0d3"
PROBE = src.PUBLIC / "trial.json"
WORK = tuple(loop.sources()) + (
    "research/glyph_law/engine.py",
    "research/glyph_law/inputs.py",
    "research/glyph_law/reserve.py",
    "radial/stream_whole_ink.py",
    "radial/ilm/redraw.py",
    "radial/glyph_law.py",
    "research/pack_stream_draws.py",
)


def pins():
    return {p: sha(p) for p in WORK}


def admit(owner):
    src.bounds(20, True)
    if (
        owner.world != 1
        or torch.cuda.mem_get_info()[0] < 20 * src.FACTOR
        or "4090 D" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("One 4090 D with 20 GiB free is required")
    if sha(src.INPUTS) != SOURCE:
        raise ValueError("Unverified training materials")
    cert = read(src.INPUTS)
    assert cert["code"] == sha("research/glyph_law/inputs.py")
    src.authenticate()
    plan, note = src.order()
    assert note == cert["plan"] and src.stressful(plan) == cert["stress"]
    return plan, cert


def limits(start, maximum):
    r = resources(start)
    if (
        r["allocated"] > 19 * src.FACTOR
        or r["swap"]
        or r["cgroup_peak"] > 20 * src.FACTOR
        or r["wall_seconds"] > maximum
    ):
        raise RuntimeError("Exceeded allocation", r)
    return r


def rates(step, total, arm):
    if not 1 <= step <= total or arm not in src.ARMS:
        raise ValueError("Invalid arm or update")
    w = ceil(0.03 * total)
    scale = step / w if step <= w else 0.54 + 0.46 * cos(pi * (step - w) / (total - w))
    return dict(
        page=0.000025 * scale,
        decoder=0.00015 * scale,
        paint=(0.00003 if arm == "repeat" else 0.001) * scale,
    )


def categorical(net, b, index, truth):
    # The program is read only on the teacher side of this boundary.
    note = b.event
    good = note != learn.pen.IGNORE
    weight = torch.where((note == learn.pen.FIND) | (note == learn.pen.BREAK), learn.LOOKUP, 1.0)
    memory = net.encode(b.pixels, b.roles)
    h, _ = net.decode(memory, b.history)
    gate = net.verbs(memory, h)
    start = net.starts(memory, h)
    end = net.stops(memory, h, b.first)
    act = learn.cross(gate, note.masked_fill(~good, 0)) * good
    pointer = learn.cross(start, b.first) + learn.cross(end, b.last)
    verb = (act * weight + pointer * (note == learn.pen.LIFT) * learn.LIFT).sum()
    hidden = net.stroke(h).flatten(0, 1).index_select(0, index)
    expected = learn.as_bytes(b.ink.flatten(0, 1).index_select(0, index))
    row = net.paint.bank.index_select(0, truth)
    torch._assert_async((row == expected).all(), "Teacher image and categorical quotient disagree")
    return verb + net.paint.study(hidden, truth)


@dataclass
class Batches:
    plan: object
    archive: object
    device: object
    views: object
    labels: object

    @classmethod
    def open(cls, plan, device):
        return cls(
            plan,
            sched.Archive(),
            device,
            learn.add_views(device),
            load_file(str(src.atlas.TABLE))["labels"].numpy(),
        )


class Trainer:
    def __init__(self, data, cert, arm):
        self.arm = arm
        self.data = data
        self.net, self.names = src.initialized(arm, data.device)
        if src.state(self.net) != cert["variants"][arm]:
            raise ValueError("Original state mismatch")
        self.opt = learn.optimizer(self.net, True)

    def update(self, k):
        data = self.data
        speed = rates(k + 1, len(data.plan.batch), self.arm)
        n = int(data.plan.batch[k]["active"])
        assert n > 0
        for group in self.opt.param_groups:
            group["lr"] = speed[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        draw = 0
        count = 0
        cost = 0
        for lane in (0, 1):
            x, y = data.archive.pack(data.plan, k, lane)
            seed = sched.SEED + 2 * (src.OFFSET + k + 1) + lane
            b = learn.observe(x, y, data.views, seed, training=True)
            event = y[:, :, 0].reshape(-1)
            count += int(np.count_nonzero(event != learn.pen.IGNORE))
            positions = np.flatnonzero(event == learn.pen.DRAW)
            draw += len(positions)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.arm == "repeat":
                    value, _ = learn.objective(self.net, self.names, b, measure=False)
                else:
                    labels = data.labels[y[:, :, 1].reshape(-1)[positions]]
                    assert np.all(labels >= 0)
                    index = torch.from_numpy(positions).to(data.device, non_blocking=True)
                    truth = torch.from_numpy(labels.astype(np.int64)).to(data.device, non_blocking=True)
                    value = categorical(self.net, b, index, truth)
            (value * (1.0 / n)).backward()
            cost = cost + value.detach().double()
            del b
        if count != n:
            raise ValueError("Action totals differ", count, n)
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        torch._assert_async(torch.isfinite(norm) & torch.isfinite(cost), "Nonfinite update")
        self.opt.step()
        return torch.stack((cost, norm.double())), n, draw
