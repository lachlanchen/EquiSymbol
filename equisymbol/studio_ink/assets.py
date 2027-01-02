"""Activate verified small heads on the same language weights, one at a time."""

from pathlib import Path
from safetensors.torch import load
import torch

from equisymbol.letter_parts import port
from equisymbol.open_quote import model, pages, pen
from . import active

HERE = Path(__file__).resolve().parents[2] / ".local/stream-v1"


def tensors(name, key):
    if not key:
        raise ValueError("This option is unavailable in this installation")
    raw = (HERE / name).read_bytes()
    if port.stamp(raw) != key:
        raise ValueError("Check the installed model files")
    values = load(raw)
    if not values or not all(torch.isfinite(v).all().item() for v in values.values()):
        raise ValueError("Bad weight values")
    return values


def regular(standard):
    values = tensors("open-quote/shared.safetensors", active.SHARED)
    source = standard.net
    table = model.Registers(model.prototypes(source, standard.tape), "shared")
    table.load_state_dict(values, strict=True)
    return table.to(source.output.device).eval().requires_grad_(False)


def attach(fixed, table):
    return pen.Pen(pages.Book(fixed.tape), fixed.net, table)


def gaps(letters):
    from equisymbol.reading_spaces import gap, vision

    if not active.GAPS:
        raise ValueError("Letter spacing is unavailable")
    key, peak, limit = active.GAPS
    net = gap.Spaces()
    net.load_state_dict(tensors("reading-spaces/gaps.safetensors", key), strict=True)
    rules = gap.Rules(net.eval().requires_grad_(False), peak, limit)
    return port.Port(vision.Sensor(letters.sensor.net, rules), "spaces", key)


def switch(tasks, mode):
    if mode not in active.WRITING:
        raise ValueError("This writing task is unavailable")
    if mode not in tasks.deltas:
        data = tensors("written-numbers/" + mode + ".safetensors", active.WRITING[mode])
        ref = tasks.deltas["reader"]
        if data.keys() != ref.keys() or any(
            data[k].shape != v.shape or data[k].dtype != v.dtype for k, v in ref.items()
        ):
            raise ValueError("Incompatible writing update")
        tasks.deltas[mode] = data
    tasks.select(mode)
