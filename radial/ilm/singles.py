"""An interchangeable copy policy for the visible writer.

Only the training teacher receives symbol equivalences. At inference the trained
matrices occupy exactly the original five heads, with no branching or new inputs.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np
from safetensors.torch import load, save
import torch

from ..stream_visible_reply import DRAW, LIFT, IGNORE

MODULES = ("choose", "slots", "start", "end", "length")


def relabel(source, program):
    """Choose the first matching unit for any drawing already in the input.

    Inputs are compact corpus arrays. Each key identifies an exact member of
    the training display alphabet. The painter never takes these keys as features.
    """
    if (
        source.ndim != 2
        or program.ndim != 3
        or source.shape[0] != program.shape[0]
        or program.shape[2] != 4
        or not source.shape[1]
        or source.dtype.kind not in "iu"
        or program.dtype.kind not in "iu"
    ):
        raise ValueError("Use B×S source IDs and B×T×4 integral training programs")
    if program.dtype.itemsize < 4 or program.dtype.kind != "i":
        raise ValueError("Use signed 32 or 64 bit actions")
    match = source[:, None, :] == program[:, :, 1, None]
    match &= program[:, :, 0, None] == DRAW
    left = match.argmax(-1)
    change = match.any(-1)
    b, t = np.nonzero(change)
    pos = left[b, t]
    y = program.copy()
    y[b, t, 0] = LIFT
    y[b, t, 1] = 0
    y[b, t, 2] = pos
    y[b, t, 3] = pos
    if len(b) and not np.array_equal(source[b, pos], program[b, t, 1]):
        raise ValueError("Lift points to another picture")
    return y, change


def named(model):
    return {name: x for name, x in model.named_parameters() if name.partition(".")[0] in MODULES}


def exported(model):
    state = named(model)
    if {k.partition(".")[0] for k in state} != set(MODULES):
        raise ValueError("Expected a visible writer")
    return save({k: x.detach().cpu().contiguous() for k, x in sorted(state.items())})


def apply(model, file, expected):
    data = Path(file).read_bytes()
    if not expected or sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected visual copy policy")
    state = load(data)
    target = named(model)
    if (
        not target
        or set(state) != set(target)
        or any(
            t.dtype != state[k].dtype or t.shape != state[k].shape or not torch.isfinite(state[k]).all()
            for k, t in target.items()
        )
    ):
        raise ValueError("Invalid head schema or nonfinite tensor")
    with torch.no_grad():
        for k, t in target.items():
            t.copy_(state[k])
    return model


def score(model, b, scale=2.0, *, mixed=False):
    """Factor the likelihood at the decision layer. Skip frozen pixel-loss terms."""
    import torch.nn.functional as F
    from ..stream_visible_reply import FIND, BREAK

    def ce(x, y):
        return F.cross_entropy(x.transpose(1, 2).contiguous(), y.long(), reduction="none")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        m = model.encode(b.pixels, b.roles)
        h, _ = model.decode(m, b.history)
    page = m.visible.float()
    start, end = model.slots(page).chunk(2, dim=-1)
    m = m._replace(visible=page, start=start, end=end)
    h = h.float()
    note = b.event
    act = model.verbs(m, h)
    left = model.starts(m, h)
    right = model.stops(m, h, b.first)
    live = note != IGNORE
    take = note == LIFT
    controls = (note == FIND) | (note == BREAK)
    loss = ce(act, note.masked_fill(~live, 0)) * live * torch.where(controls, scale, 1.0)
    address = (ce(left, b.first) + ce(right, b.last)) * take
    total = (loss + address).sum() / live.sum().clamp_min(1)
    with torch.no_grad():
        verb = (act.argmax(-1) == note) & live
        correct = (~take | ((left.argmax(-1) == b.first) & (right.argmax(-1) == b.last))) & verb
        audit = torch.stack(
            [
                live.sum().double(),
                take.sum(),
                loss.sum().double(),
                address.sum().double(),
                verb.sum(),
                correct.sum(),
            ]
        )
    return total, audit
