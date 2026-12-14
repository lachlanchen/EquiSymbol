"""Train conditional picture sequences. No source spelling enters the net.

The name classifier is frozen on the loss side. Teacher feedback passes
through the same visible summary as an unprompted reply. All weights used
for averaging are obtained from the retained, unpadded programs.
"""

from __future__ import annotations
from typing import NamedTuple
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from radial import stream_visible_reply as pen
from radial import stream_page_fill as prior
from research import stream_visual_pretraining as pre
from research import stream_visual_dialogue as d
from research import stream_reply_spans as teacher
from research import stream_reply_illustrations as mixed

SEED = 8122952
PAINT = 24.0
LOOKUP = 2.0
LIFT = 1.0
DISTORT = 0.13
NAMES = (
    "valid",
    "gates",
    "selections",
    "beginnings",
    "endings",
    "intervals",
    "labels",
    "spelled",
    "mse",
    "closes",
    "stopped",
    "complete",
    "examples",
    "gate_nats",
    "lift_nats",
    "symbol_nats",
    "glyphs",
    "accurate_steps",
    "written",
    "placed",
)


def make(replay, device):
    base = pen.Writer()
    readout = prior.Names()
    original = prior.load_parts(
        replay, prior.ROOT, None, device, {"context": base.page, "canvas": base.paint, "names": readout}
    )
    base.requires_grad_(True).train().to(device)
    return base, readout, original


def optimizer(actor, cuda):
    collections = {}
    for name, parameter in actor.named_parameters():
        role = name.split(".")[0]
        kind = role if role in ("page", "paint") else "decoder"
        collections.setdefault((kind, parameter.ndim >= 2), []).append(parameter)
    return torch.optim.AdamW(
        [
            dict(params=value, kind=kind, weight_decay=0.08 if decay else 0.0)
            for (kind, decay), value in collections.items()
        ],
        lr=0.0001,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=cuda,
    )


class Input(NamedTuple):
    pixels: torch.Tensor
    roles: torch.Tensor
    history: pen.Canvas
    event: torch.Tensor
    ink: torch.Tensor
    digits: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor


def as_bytes(normalized):
    return (normalized.float() * 255.0).round().clamp(0, 255).byte()


def history(stamps, images, event, start, last, random=None):
    # Blanked and attenuated teacher strokes make the prior visible state less
    # predictable. No perturbation is applied to a lifted image or to scoring.
    if random is not None:
        options = dict(device=images.device, generator=random)
        u = torch.rand(*event.shape, 1, **options)
        fade = torch.rand(*event.shape, 1, **options)
        # Fixed-scale irregular dropout. A zero value denotes white.
        w = torch.rand(images.shape, **options)
        broken = (images.float() * (0.6 + 0.4 * fade) * (w > 0.12)).round().byte()
        disturbed = torch.where(u < DISTORT / 5, 0, broken)
        images = torch.where((event == pen.DRAW).unsqueeze(-1) & (u < DISTORT), disturbed, images)
    return pen.display(stamps, images, event, start, last).shift()


def add_views(device):
    book = load_file(str(d.TYPED))
    small = load_file(str(teacher.HERE / "extra.safetensors"))
    visual = load_file(str(mixed.HERE / "atlas.safetensors"))
    saved = load_file(str(pre.material.ATLAS))
    keys = torch.cat((book["keys"], small["keys"], visual["keys"], visual["aliases"])).long()
    appear = torch.cat((book["canonical"], small["canonical"], visual["letters"], visual["images"]))
    if (
        len(keys.unique()) != len(keys)
        or keys.min() < 0
        or keys.max() >= d.END
        or len(keys) != len(appear)
    ):
        raise ValueError("Disjoint, complete optical keys required")
    return pre.Images(dict(keys=keys, canonical=appear), saved["frozen"], saved["style"], device)


def observe(source, program, views, seed, *, mode="mix", training=True):
    if (
        source.ndim != 2
        or program.ndim != 3
        or program.shape[0] != len(source)
        or program.shape[-1] != 4
    ):
        raise ValueError("Expected complete sources and aligned actions")
    where = views.place
    rng = torch.Generator(device=where).manual_seed(seed)
    p = torch.from_numpy(source).to(where, non_blocking=True)
    y = torch.from_numpy(program).to(where, non_blocking=True).long()
    note, ink, a, b = y.unbind(-1)
    flags = (p - d.END + 1).clamp_min(0).long()
    safe = p.masked_fill(flags != pen.CELL, d.END)
    slot = views.lookup[safe].long()
    # Non-draw actions have no name, so assign their unused training targets
    # to the same valid dummy index. Its pixels can never reach the state.
    canonical = views.lookup[ink.masked_fill(note != pen.DRAW, d.END)].long()
    torch._assert_async((slot >= 0).all() & (canonical >= 0).all(), "Observation missing")
    seen = views.views(slot, mode, rng).masked_fill((flags != pen.CELL).unsqueeze(-1), 0.0)
    stamp = as_bytes(seen[..., 128:])
    seen[..., 128:] = stamp.float() / 255.0
    expected = as_bytes(views.views(canonical, "print", rng)[..., 128:])
    previous = history(stamp, expected, note, a, b, rng if training else None)
    return Input(seen, flags, previous, note, expected.float() / 255.0, pre.law(ink), a, b)


def cross(logits, truth):
    return F.cross_entropy(logits.flatten(0, 1), truth.flatten(), reduction="none").view(truth.shape)


def objective(model, names, batch, measure=True):
    note = batch.event
    good = note != pen.IGNORE
    draw = note == pen.DRAW
    lift = note == pen.LIFT
    gate, gray, start, stop = model(batch.pixels, batch.roles, batch.history, batch.first)
    act = cross(gate, note.masked_fill(~good, 0)) * good
    addr = (cross(start, batch.first) + cross(stop, batch.last)) * lift
    read = names(gray)
    spell, exact = pre.digit_loss(read, batch.digits)
    error = (gray - batch.ink).square().mean(-1)
    whole = (spell + error * PAINT) * draw
    # Downweight dependence on the order of padded batches. Count a lift
    # once regardless of length. Two event types are rare lookup punctuation.
    cost = act * torch.where((note == pen.FIND) | (note == pen.BREAK), LOOKUP, 1.0) + LIFT * addr + whole
    loss = cost.sum()
    if not measure:
        return loss, None
    with torch.no_grad():
        choose = (gate.argmax(-1) == note) & good
        a = (start.argmax(-1) == batch.first) & lift
        b = (stop.argmax(-1) == batch.last) & lift
        hit = choose & (~draw | exact) & (~lift | (a & b))
        display = draw.long() + lift * (batch.last - batch.first + 1)
        reports = [
            good.sum(),
            choose.sum(),
            lift.sum(),
            a.sum(),
            b.sum(),
            (a & b).sum(),
            draw.sum(),
            (draw & exact).sum(),
            (error * draw).sum(),
            (note == pen.HALT).sum(),
            (choose & (note == pen.HALT)).sum(),
            (hit | ~good).all(1).sum(),
            torch.ones_like(hit[:, 0]).sum(),
            act.sum(),
            addr.sum(),
            (spell * draw).sum(),
            display.sum(),
            hit.sum(),
            (draw & hit).sum(),
            (lift & hit).sum(),
        ]
        return loss, torch.stack([v.double() for v in reports])


def summary(t):
    counts = dict(zip(NAMES, t.detach().cpu().tolist(), strict=True))

    def ratio(a, b):
        return None if not counts[b] else counts[a] / counts[b]

    return dict(
        observations=counts,
        action=ratio("gates", "valid"),
        address=ratio("placed", "selections"),
        spelling=ratio("written", "labels"),
        end=ratio("stopped", "closes"),
        ink_error=ratio("mse", "labels"),
        agreement=ratio("accurate_steps", "valid"),
        all=ratio("complete", "examples"),
        unweighted_nats=(counts["gate_nats"] + counts["lift_nats"] + counts["symbol_nats"])
        / counts["valid"],
    )
