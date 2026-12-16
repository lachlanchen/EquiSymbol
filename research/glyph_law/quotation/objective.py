"""Fit only the part of the model that addresses the current page."""

from __future__ import annotations

from hashlib import sha256
from math import ceil, pi, cos
from pathlib import Path
import numpy as np
import torch

from equisymbol import quotation as qr
from radial import stream_written_page as page
from radial.stream_folio import Folio
from radial.ilm.checkpoint import CheckpointPen
from research.glyph_law import inputs as src
from research.glyph_law.quotation import prepare, data as d
from research.glyph_law.engine import limits
from research.stream_legend import read, sha

TRIAL = d.PUBLIC / "trial.json"
PARENT = src.LOCAL / "shared/writer.safetensors"
FIT = Path("research/glyph_law/quotation/fit.py")
STEPS = 3
SEED = 8125940
EXTRA = (
    "research/glyph_law/quotation/objective.py",
    "radial/ilm/checkpoint.py",
    "radial/glyph_law.py",
    "radial/stream_visible_reply.py",
    "radial/stream_visible_steps.py",
    "radial/stream_page_fill.py",
    "research/glyph_law/inputs.py",
    "research/glyph_law/engine.py",
    "research/train_stream_pages.py",
    "research/glyph_law/fit.py",
)


def pins():
    return {name: sha(name) for name in EXTRA}


def material(owner, pin):
    src.bounds(16, True)
    if (
        owner.world != 1
        or torch.cuda.mem_get_info()[0] < 20 * 2**30
        or "4090 D" not in torch.cuda.get_device_name()
    ):
        raise ValueError("An unshared 4090 D with 20 GiB free is required")
    return prepare.validate(pin)


def finish(start, maximum):
    cost = limits(start, maximum)
    if cost["cgroup_peak"] > 16 * 2**30:
        raise RuntimeError("Address training exceeded RAM bound")
    return cost


def _ordered(bins, ids, lengths, arm):
    batch = []
    width = 0
    for i in ids:
        original, variant = map(int, bins[i])
        need = (int(lengths[original]) + 3) // 4 * 4
        assert 0 < int(lengths[variant]) <= lengths[original] <= d.PLATE
        if len(batch) == 32 or (len(batch) + 1) * max(width, need) > 16384:
            if not batch:
                raise ValueError("An entire page must fit")
            yield width, tuple(batch)
            width, batch = 0, []
        width = max(width, need)
        batch.append(original if arm == "plain" else variant)
    if batch:
        yield width, tuple(batch)


def course(bins, lengths, arm):
    if arm not in d.ARMS or len(bins) != len(lengths):
        raise ValueError("Invalid book or arm")
    assert np.array_equal(bins[:, 1], np.arange(len(lengths)))
    # Keep repeated training presentations of one question in separate
    # blocks. Sorting uses only the length of the original natural page.
    offsets = bins[:, 1] - bins[:, 0]
    assert 0 <= offsets.min() <= offsets.max() <= 2
    batches = []
    for k in range(3):
        ids = np.flatnonzero(offsets == k)
        order = np.argsort(lengths[bins[ids, 0]], kind="stable")
        batches.extend(_ordered(bins, ids[order], lengths, arm))
    assert sum(len(x) for _, x in batches) == len(lengths)
    return [
        batches[i]
        for j in range(STEPS)
        for i in np.random.Generator(np.random.PCG64(SEED + j)).permutation(len(batches))
    ]


def plan(bins, rows, arm):
    batches = course(bins, rows[:, 1], arm)
    exposure = 0
    alternatives = 0
    padded = 0
    draws = 0
    schedule = sha256()
    # Hash both arms before updating either one. Same aligned source origin
    # and padding at every step, different pixels for two of the three views.
    paired = sha256()
    for width, indices in batches:
        ids = np.asarray(indices, dtype="<i8")
        assert len(ids) <= 32 and width * len(ids) <= 16384
        stamp = np.asarray([width, len(ids)], dtype="<i8").tobytes()
        paired.update(stamp + bins[ids, 0].astype("<i8").tobytes())
        schedule.update(stamp + ids.tobytes())
        padded += width * len(ids)
        exposure += int(rows[ids, 1].sum())
        alternatives += int(rows[ids, 3].sum())
        draws += len(ids)
    assert draws == len(rows) * STEPS and exposure <= padded
    return batches, dict(
        updates=len(batches),
        questions=draws,
        alternatives=alternatives,
        positions=exposure,
        padded=padded,
        order=schedule.hexdigest(),
        paired=paired.hexdigest(),
    )


def rate(i, steps):
    if not 1 <= i <= steps:
        raise ValueError("Unexpected step")
    n = ceil(0.05 * steps)
    return 0.0003 * (i / n if i <= n else 0.55 + 0.45 * cos(pi * (i - n) / (steps - n)))


def conditioned(model):
    values = qr.address_parameters(model)
    result = sha256()
    for name, weight in model.state_dict().items():
        if name not in values:
            result.update(name.encode())
            result.update(memoryview(weight.detach().contiguous().cpu().numpy()).cast("B"))
    return result.hexdigest()


def decode(device):
    parent = read(src.PUBLIC / "shared/fit.json")
    pointer = CheckpointPen(PARENT, parent["weights"], device=device)
    assert pointer.mode == "shared" and src.state(pointer.writer.model) == parent["variant"]
    return pointer.writer


def frozen_state(writer):
    return dict(body=conditioned(writer.model), camera=src.state_hash(writer.camera))


class Packed:
    """Cache reusable measurements of distinct physical pictures only."""

    def __init__(self, evidence, writer):
        self.device = writer.device
        with np.load(d.MATERIAL, allow_pickle=False) as file:
            self.rows = file["rows"]
            self.targets = file["targets"]
            self.aligned = file["aligned"]
            self.encoded = torch.from_numpy(file["positions"]).to(self.device)
            bank = prepare.Pool().restore(file["dictionary"], evidence["pictures_sha256"])
        assert len(self.rows) == evidence["training_decisions_per_pass"]
        # The camera is fixed, the mark IDs are opaque row indices.
        self.table = self._measure(writer.camera, bank)
        self.witness = sha256(self.table.cpu().numpy().tobytes()).hexdigest()
        self.sections = {}
        self.plans = {}
        for arm in d.ARMS:
            self.sections[arm], self.plans[arm] = plan(self.aligned, self.rows, arm)
        a, b = self.plans.values()
        assert all(a[k] == b[k] for k in ("paired", "padded", "updates", "questions"))
        self.index = torch.arange(d.PLATE, device=self.device)
        self.repeats = torch.arange(int(self.rows[:, 3].max()), device=self.device)
        self.book = torch.from_numpy(self.rows).to(self.device)
        self.ranges = torch.from_numpy(self.targets).to(self.device, dtype=torch.long)

    def _measure(self, camera, bank):
        with torch.inference_mode():
            taken = []
            for k in range(0, len(bank), 512):
                raw = page.visual.optical(camera, Folio(tuple(bank[k : k + 512])), set())
                raw[:, 128:] = (raw[:, 128:] * 255).round() / 255
                taken.append(raw)
            table = torch.cat(taken, 0)
            assert torch.isfinite(table).all() and table.shape == (len(bank), 384)
        return table.to(self.device).clone()

    def view(self, width, ids):
        assert width % 4 == 0 and width * len(ids) <= 16384
        first, size, j, n = self.book.index_select(
            0, torch.tensor(ids, dtype=torch.long, device=self.device)
        ).unbind(1)
        offsets = self.index[None, :width]
        valid = offsets < size[:, None]
        at = first[:, None] + offsets
        x = self.encoded[at.masked_fill(~valid, 0)].masked_fill(~valid, -page.pen.SOURCE_PAD)
        px = self.table[x.clamp_min(0)].masked_fill((x < 0)[:, :, None], 0)
        roles = (-x).clamp_min(0).long()
        alt = int(self.rows[list(ids), 3].max())
        p = self.repeats[None, :alt]
        present = p < n[:, None]
        ranges = self.ranges[(j[:, None] + p).masked_fill(~present, 0)]
        return px, roles, qr.Intervals(ranges[..., 0], ranges[..., 1], present)

    def hard(self):
        result = {}
        for arm in d.ARMS:
            s = self.sections[arm]

            def size(i):
                return s[i][0] * len(s[i][1])

            # Worst actual allocation types: total positions, longest
            # passage and most alternative endpoints in a batch.
            result[arm] = sorted(
                set(
                    [
                        max(range(len(s)), key=size),
                        max(range(len(s)), key=lambda i: s[i][0]),
                        max(range(len(s)), key=lambda i: self.rows[list(s[i][1]), 3].max() * size(i)),
                    ]
                )
            )
        return result

    def before(self, model, which):
        px, roles, gold = self.view(*which)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            state, h = qr.initial(model, px, roles)
        return state._replace(visible=state.visible.float()), h.float(), gold


class Learner:
    def __init__(self, writer, pages, arm):
        self.model = writer.model
        self.book = pages
        self.plan = pages.sections[arm]
        self.params = qr.freeze(self.model)
        self.opt = qr.optimizer(self.params)
        self.sizes = {k: p.numel() for k, p in self.params.items()}

    def update(self, i):
        self.opt.zero_grad(set_to_none=True)
        for group in self.opt.param_groups:
            group["lr"] = rate(i + 1, len(self.plan))
        pre = self.book.before(self.model, self.plan[i])
        losses = -qr.score(self.model, *pre)
        loss = losses.mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0, error_if_nonfinite=False)
        torch._assert_async(torch.isfinite(loss) & torch.isfinite(norm), "Nonfinite address step")
        self.opt.step()
        return torch.stack((losses.detach().sum(), norm))
