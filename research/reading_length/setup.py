"""Match every initial parameter in the one-step model."""

from hashlib import sha256
import torch

from equisymbol.reading_length.model import Length
from equisymbol.reading_on.canvas import answer
from research.reading_on import course as k, study as o


def match(net):
    h = sha256()
    for name, tensor in net.state_dict().items():
        if name.startswith("duration."):
            continue
        h.update(name.encode())
        h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def create(lessons, room):
    torch.manual_seed(k.SEED)
    net = Length(len(lessons.initial_bias))
    with torch.no_grad():
        net.draw.bias.copy_(lessons.initial_bias)
    return net.to(room.device)


def load(room, name, path, pin):
    assert name == "length"
    with torch.device("meta"):
        net = Length(len(room.basis))
    net.load_state_dict(answer.load(path, pin), assign=True, strict=True)
    return net.to(room.device).eval().requires_grad_(False)


def original(parent):
    follow = o.read("follow", parent)
    pre = o.read("preflight", follow["preflight"])
    roster = o.read("roster", pre["roster"])
    assert pre["updates"] == 0 and pre["roster"] == follow["roster"]
    assert pre["arms"]["follow"]["initial"] == follow["initial"]
    room = k.classroom(roster, pre)
    lessons = k.Lessons.get(roster)
    assert lessons.sizes == pre["epoch"] and lessons.decisions == pre["decisions"]
    return follow, roster, room, lessons
