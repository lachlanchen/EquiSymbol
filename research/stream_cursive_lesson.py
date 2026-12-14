"""Train the tied reader and pen on original free actions plus a detached optical readback."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from radial import stream_cursive as model
from radial import stream_visible_reply as pen
from radial.stream_scalar import RADIX
from research import stream_visible_training as ordinary, train_stream_glance as pretrain
from research.stream_legend import sha

pre = ordinary.pre
guide = ordinary.prior
AUX = 0.25
NAMES = ordinary.NAMES + (
    "read_clean",
    "read_drawn",
    "same_reading",
    "cross_nats",
    "kl_nats",
    "new_complete",
)
SHIFT = "35c99d53b52a42c5476c187a50755f215559d64958cb6daa34173bee2cca2e74"
add_views = ordinary.add_views
observe = ordinary.observe
cross = ordinary.cross


def initialize(arm, sheet_pin, replay, device):
    if sha(pretrain.REG) != SHIFT:
        raise ValueError("Need the registered shifted page experiment")
    doc = pretrain.document("paint", "shift", sheet_pin, SHIFT, sha(pretrain.ADMISSION))
    assert doc["steps"] == 16384
    fields = {
        k.removeprefix("field."): v for k, v in load_file(doc["file"]).items() if k.startswith("field.")
    }
    torch.manual_seed(model.SEED)
    actor = model.Cursive(arm, initial=fields).train().to(device)
    expected = {"tied": 537019, "separate": 561595}
    assert sum(p.numel() for p in actor.parameters()) == expected[arm]
    names = guide.Names()
    frozen = guide.load_parts(replay, guide.ROOT, None, device, {"names": names})
    assert not names.training and not any(p.requires_grad for p in names.parameters())
    return actor, names, dict(pretraining=doc["weights"], teacher=frozen)


def transfer(student, teacher):
    """KL(teacher || student) at unit temperature, summed over all three digits."""
    if student.shape != teacher.shape or student.size(-1) != sum(RADIX):
        raise ValueError("Incompatible reading head")

    def laws(z):
        return [F.log_softmax(x, dim=-1) for x in z.float().split(RADIX, -1)]

    return sum(
        ((y - x) * y.exp()).sum(-1) for x, y in zip(laws(student), laws(teacher.detach()), strict=True)
    )


def objective(writer, names, batch, measure=True):
    note = batch.event
    good = note != pen.IGNORE
    draw = note == pen.DRAW
    lift = note == pen.LIFT
    gate, gray, start, stop, clean, read = writer(
        batch.pixels[..., 128:], batch.roles, batch.history, batch.first, batch.ink
    )
    act = cross(gate, note.masked_fill(~good, 0)) * good
    addr = (cross(start, batch.first) + cross(stop, batch.last)) * lift
    prediction = names(gray)
    spell, exact = pre.digit_loss(prediction, batch.digits)
    plain, typed = pre.digit_loss(clean, batch.digits)
    mimic = transfer(read, prediction)
    error = (gray - batch.ink).square().mean(-1)
    cost = (
        act * torch.where((note == pen.FIND) | (note == pen.BREAK), ordinary.LOOKUP, 1.0)
        + ordinary.LIFT * addr
    )
    primary = cost + draw * (spell + error * ordinary.PAINT)
    loss = primary.sum() + AUX * ((plain + mimic) * draw).sum()
    if not measure:
        return loss, None
    with torch.no_grad():

        def digits(scores):
            return torch.stack([v.argmax(-1) for v in scores.split(RADIX, -1)], -1)

        issued = digits(read)
        own = (issued == batch.digits).all(-1)
        matched = (issued == digits(prediction)).all(-1)
        choose = (gate.argmax(-1) == note) & good
        a = (start.argmax(-1) == batch.first) & lift
        b = (stop.argmax(-1) == batch.last) & lift
        shared = choose & (~lift | (a & b))
        hit = shared & (~draw | exact)
        separate = shared & (~draw | own)
        display = draw.long() + lift * (batch.last - batch.first + 1)
        nonempty = good.any(1)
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
            ((hit | ~good).all(1) & nonempty).sum(),
            nonempty.sum(),
            act.sum(),
            addr.sum(),
            (spell * draw).sum(),
            display.sum(),
            hit.sum(),
            (draw & hit).sum(),
            (lift & hit).sum(),
            (typed & draw).sum(),
            (own & draw).sum(),
            (matched & draw).sum(),
            (plain * draw).sum(),
            (mimic * draw).sum(),
            ((separate | ~good).all(1) & nonempty).sum(),
        ]
        assert len(reports) == len(NAMES)
        return loss, torch.stack([x.double() for x in reports])


def summary(t):
    normal = ordinary.summary(t[: len(ordinary.NAMES)])
    counts = dict(zip(NAMES, t.detach().cpu().tolist(), strict=True))
    normal["observations"] = counts
    for old, new in [
        ("read_clean", "clean_label"),
        ("read_drawn", "own_label"),
        ("same_reading", "agreement_with_guide"),
    ]:
        normal[new] = counts[old] / counts["labels"] if counts["labels"] else None
    normal["own_complete"] = counts["new_complete"] / counts["examples"]
    return normal
