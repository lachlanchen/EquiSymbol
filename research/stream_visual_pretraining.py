"""The trainable context model sees only 384 observations and structural roles.

The teacher is the measured 16×16 ink at the same position in a clean
training face. The input is a different printing, a typed glyph, or a mask.
"""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.stream_scalar import RADIX
from radial.stream_visual_encoder import GLYPH, TURN, MASK, PAD, AREA, EYE
from research import prepare_stream_pages as material
from research.stream_page_index import EDGE, PAD as EMPTY, WINDOW

MATERIAL = material.DATA
SEED = 8122685
HIDDEN = 144
KNOWN = 24
COUNT = HIDDEN + KNOWN
BLOCKS = (1, 2, 3, 4, 6, 8, 12)
OBJECTIVE = dict(pixels=24.0, control=0.16, visible=0.12)
LABELS = (
    "masked",
    "exact",
    "bits",
    "square",
    "visible",
    "visible_exact",
    "visible_bits",
    "visible_square",
    "ground_exact",
    "ground_bits",
    "covered",
    "total",
)
LOG2 = math.log(2.0)
GESTURES = (0, 0, 0, 0, 0, 0, 1, 2, 3, 0)
FACES = (-1, -1, -1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, -2)
assert all(HIDDEN % d == KNOWN % d == WINDOW % d == 0 for d in BLOCKS)


def law(keys):
    """A reversible product address excluding the surrogate hole."""
    u = keys.long()
    x = u - (u >= 0xE000).long() * 2048
    return torch.stack([x // 6144, (x // 64) % 96, x % 64], -1)


def digit_loss(scores, digits):
    if scores.shape[:-1] != digits.shape[:-1] or scores.shape[-1] != sum(RADIX) or digits.shape[-1] != 3:
        raise ValueError("Require one address per glyph")
    losses = []
    hits = []
    for x, y in zip(
        scores.flatten(0, -2).float().split(RADIX, 1), digits.flatten(0, -2).unbind(-1), strict=True
    ):
        losses.append(F.cross_entropy(x, y, reduction="none"))
        hits.append(x.detach().argmax(-1) == y)
    return sum(losses).view(digits.shape[:-1]), torch.stack(hits).all(0).view(digits.shape[:-1])


@dataclass
class Task:
    inputs: torch.Tensor
    roles: torch.Tensor
    sites: torch.Tensor
    targets: torch.Tensor
    ink: torch.Tensor
    valid: torch.Tensor
    supported: torch.Tensor


def positions(n, d, device, rng):
    # Random phase avoids teaching a recognizer that gaps start on patch edges.
    if d not in BLOCKS:
        raise ValueError("Use registered sizes")
    offsets = torch.randint(0, d, (n, 1), device=device, generator=rng)
    groups = torch.rand((n, WINDOW // d), device=device, generator=rng)
    keys = groups.argsort(dim=-1)[:, : COUNT // d]
    marks = (keys[:, :, None] * d + torch.arange(d, device=device)).flatten(1)
    return (marks + offsets) % WINDOW


class Images:
    def __init__(self, typed, forms, style, device):
        if (
            typed["canonical"].shape != (len(typed["keys"]), EYE)
            or style.ndim != 2
            or forms.shape[-1] != EYE
            or forms.shape[0] != 4
            or style.size(0) != 10
        ):
            raise ValueError("Changed physical material")
        keys = typed["keys"].long()
        n = len(keys)
        self.n = n
        self.faces = style.size(1)
        self.place = device
        self.nforms = forms.shape[1]
        self.ink = torch.cat((typed["canonical"].half(), forms.flatten(0, 1).half()), dim=0).to(device)
        self.palette = style.long().to(device)
        self.lookup = torch.full((EMPTY + 1,), -1, dtype=torch.int32)
        self.lookup[keys] = torch.arange(n, dtype=torch.int32)
        self.lookup[EDGE:] = 0
        self.lookup = self.lookup.to(device)
        self.font = torch.tensor(FACES, device=device)
        self.jitter = torch.tensor(GESTURES, device=device)

    @classmethod
    def load(cls, device):
        saved = load_file(str(material.ATLAS))
        typed = load_file(str(MATERIAL / "typed.safetensors"))
        return cls(typed, saved["frozen"], saved["style"], device)

    def views(self, identities, which, rng):
        n, t = identities.shape
        device = identities.device
        name = identities.clamp(0, self.faces - 1)
        if which == "typed":
            return self.ink[identities].float()
        if which == "mix":
            face = self.font[torch.randint(0, len(FACES), (n, 1), device=device, generator=rng)]
            jitter = self.jitter[torch.randint(0, len(GESTURES), (n, 1), device=device, generator=rng)]
            # A mixture of shapes in the same sentence, with no answer-dependent selection.
            random = torch.randint(-1, 2, (n, t), device=device, generator=rng)
            face = torch.where(face == -2, random, face)
        elif which == "print":
            face = jitter = torch.zeros((), dtype=torch.long, device=device)
        else:
            raise ValueError("Unknown presentation")
        source = self.n + jitter * self.nforms + self.palette[face.clamp_min(0), name]
        at = torch.where((face >= 0) & (identities < self.faces), source, identities)
        return self.ink[at].float()

    def task(self, scalars, d, seed, which="mix"):
        if scalars.ndim != 2 or scalars.shape[1] != WINDOW:
            raise ValueError("Expected complete page windows")
        device = self.place
        rng = torch.Generator(device=device).manual_seed(seed)
        n = len(scalars)
        ids = self.lookup[scalars].long()
        # Structural rows are never output labels. Illegal scalar addresses
        # fail via index_select rather than wrapping around the bank.
        if ids.device.type == "cpu" and ids.min() < 0:
            raise ValueError("Unknown corpus code")
        torch._assert_async((ids >= 0).all(), "Missing physical training image")
        chosen = positions(n, d, device, rng)
        targets = scalars.gather(1, chosen)
        valid = targets < EDGE
        expected = self.views(ids.gather(1, chosen), "print", rng)[..., 128:]
        digits = law(torch.where(valid, targets, 0))
        hidden = torch.zeros_like(scalars, dtype=torch.bool)
        hidden.scatter_(1, chosen[:, :HIDDEN], True)
        roles = torch.where(
            scalars == EMPTY, PAD, torch.where(scalars == EDGE, TURN, torch.where(hidden, MASK, GLYPH))
        )
        observed = self.views(ids, which, rng)
        # Erase the observations at masked sites before the forward call.
        x = observed.masked_fill((roles != GLYPH)[..., None], 0)
        return Task(
            x, roles, chosen, digits, expected, valid, (ids.gather(1, chosen) < self.faces) & valid
        )


def losses(net, task):
    """Return loss and additive, unnormalised evidence, including all hidden sites."""
    ink, scores = net(task.inputs, task.roles, task.sites)
    cost, hit = digit_loss(scores, task.targets)
    truth = task.ink
    if truth.shape[-1] != AREA:
        raise ValueError("Unexpected target size")
    # Reuse the very same decoder on the clean training observations.
    core = getattr(net, "module", net)
    clean, known = digit_loss(core.names(truth), task.targets)
    error = (truth - ink).square().mean(-1)
    held, seen = task.valid.split((HIDDEN, KNOWN), dim=1)
    whole = cost + error * OBJECTIVE["pixels"] + OBJECTIVE["control"] * clean
    train = whole * task.valid
    objective = train[:, :HIDDEN].sum() / held.sum().clamp_min(1) + OBJECTIVE["visible"] * train[
        :, HIDDEN:
    ].sum() / seen.sum().clamp_min(1)
    with torch.no_grad():
        counts = []
        for key, slice_ in [(held, slice(None, HIDDEN)), (seen, slice(HIDDEN, None))]:
            counts.extend(
                [
                    key.sum(),
                    (hit[:, slice_] & key).sum(),
                    (cost[:, slice_] * key).sum() / LOG2,
                    (error[:, slice_] * key).sum(),
                ]
            )
        counts.extend(
            [
                (known & task.valid).sum(),
                (clean * task.valid).sum() / LOG2,
                task.supported.sum(),
                task.valid.sum(),
            ]
        )
        stats = torch.stack(counts).double()
    return objective, stats


def report(total):
    values = dict(zip(LABELS, total.tolist(), strict=True))
    for item in ("masked", "visible", "total"):
        if values[item] <= 0:
            raise ValueError("Missing observations")
    for item in ("exact", "bits", "square"):
        values[item + "_mean"] = values[item] / values["masked"]
        key = "visible_" + item
        values[key + "_mean"] = values[key] / values["visible"]
    values["ground_accuracy"] = values["ground_exact"] / values["total"]
    values["ground_bits_mean"] = values["ground_bits"] / values["total"]
    return values


class Pages:
    def __init__(self, codec, part):
        self.source = material.reader(codec, part)
        self.part = part
        self.rows = [
            np.memmap(MATERIAL / (part + "-" + g + ".idx"), "<u8", "r") for g in material.GROUPS
        ]

    def pull(self, indices):
        # Column 1 is the global page key within a collection.
        if indices.dtype != np.uint64 or indices.ndim != 2 or indices.shape[1] != 2:
            raise ValueError("Indices expected")
        actual = indices.copy()
        for i in np.unique(indices[:, 0]):
            select = indices[:, 0] == i
            actual[select, 1] = self.rows[i][indices[select, 1]]
        return self.source.get(actual)

    def probe(self, start, n):
        k = np.arange(start, start + n, dtype=np.uint64)
        g = k % len(self.rows)
        p = k // len(self.rows)
        assert max(p) < min(len(s) for s in self.rows)
        return self.pull(np.stack((g, p), 1))


def fetch(views, values, step, which="mix"):
    t = torch.from_numpy(values).to(views.place, non_blocking=True)
    return views.task(t, BLOCKS[(step * 1949 + 27) % len(BLOCKS)], SEED + step * 31, which)


def update(model, opt, group, number, lr, produce, amp=True):
    """One step with an identical global draw on one or two cards."""
    if number % group.world:
        raise ValueError("One block per card")
    pieces = number // group.world
    net = getattr(model, "module", model)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    losses_seen = None
    for k in range(pieces):
        view = produce(k * group.world + group.rank)
        final = k + 1 == pieces
        with nullcontext() if group.world == 1 or final else model.no_sync():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                term, stats = losses(model, view)
            (term / pieces).backward()
        values = torch.cat((term.detach()[None].double() / pieces, stats))
        losses_seen = values if losses_seen is None else values + losses_seen
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    torch._assert_async(torch.isfinite(norm), "Nonfinite gradient")
    opt.step()
    return torch.cat((losses_seen, norm.detach()[None].double()))
