"""Return the projected page appearance behind a physical mark.

The only tables in this layer are temporary area weights, positions and
the projected rows of *this* batch. All tensors disappear with the prompt.
"""

from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn.functional import normalize

from . import illustration as form, inline as m, network, prompt, surface

ARMS = ("address", "return")
FACTOR = 0.5


def area(ids, grid, layout, width, left, *, shift=False, swap=None):
    """Map merged page cells, excluding special tokens, padding and question."""
    start = ids.index(prompt.IMAGE_ID)
    a = layout.weights(grid)
    if any(
        k != prompt.IMAGE_ID for k in ids[start : start + a.shape[1]]
    ) or start + a.shape[1] > len(ids):
        raise ValueError("Page span not contiguous")
    if width < len(ids) or (shift and swap is not None):
        raise ValueError("Invalid row control")
    n = len(layout.rows)
    if shift:
        a[:n] = np.roll(a[:n], -1, axis=0)
    if swap is not None:
        j, k = swap
        if j == k or min(j, k) < 0 or max(j, k) >= n:
            raise ValueError("Pair outside page")
        a[[j, k]] = a[[k, j]]
    offset = start + (width - len(ids) if left else 0)
    w = np.zeros((m.N, width), np.float32)
    w[:, offset : offset + a.shape[1]] = a
    return w


class Memory:
    def __init__(self, ports, weights, device):
        self.matrix = torch.as_tensor(np.stack(weights), device=device)
        self.keys = torch.as_tensor(ports.pictures, device=device)
        self.units = None
        self.ids = None

    def replace(self, layer, args):
        x = args[0]
        if (
            x.ndim != 3
            or self.ids is None
            or self.ids.shape != x.shape[:2]
            or x.shape[0] != self.matrix.shape[0]
        ):
            raise ValueError("Mismatched projected sequence and physical feedback")
        if self.units is None:
            if x.shape[1] != self.matrix.shape[2]:
                raise ValueError("The initial pass must see the complete page")
            means = torch.bmm(self.matrix, x.float())
            self.units = normalize(means, dim=-1)
        indices = self.ids[..., None] == self.keys
        j = indices.int().argmax(-1)
        rows = self.units.gather(1, j[..., None].expand(-1, -1, x.size(2)))
        # The original state already contains tag plus digit.
        old = x.float()
        scale = FACTOR * torch.linalg.vector_norm(old, dim=-1, keepdim=True)
        result = torch.where(
            indices.any(-1, keepdim=True), (old + scale * rows).to(x.dtype), x
        )
        return (result, *args[1:])

    @contextmanager
    def attach(self, trunk):
        h = trunk.language_model.layers[0].register_forward_pre_hook(self.replace)
        try:
            yield self
        finally:
            h.remove()
            self.units = None
            self.ids = None


@contextmanager
def training(trunk, ports, rows, ids, arm):
    if arm == "address":
        yield
        return
    if arm != "return":
        raise ValueError("Unrecognized feedback")
    weights = [
        area(
            x["ids"],
            x["planes"][0]["grid"],
            form.Layout(**x["layout"]),
            ids.shape[1],
            False,
        )
        for x in rows
    ]
    with Memory(ports, weights, ids.device).attach(trunk) as mem:
        mem.ids = ids
        yield


@dataclass(frozen=True)
class Job:
    question: prompt.Plane
    page: prompt.Plane
    table: object
    layout: form.Layout
    forced: object = None
    shift: bool = False
    swap: tuple[int, int] | None = None


def insert(pen, ink):
    """Insert the physical object itself. Ordinary reverse readback supplies its code."""
    if pen.path or pen.closed:
        raise ValueError("A supplied mark can only come first")
    event = surface.Stroke(m.Folio((ink,)), "picture", 1)
    code = pen.ids.feedback(pen.bank, event)
    pen.path.append(event)
    pen.feedback.append(code)
    return code


@contextmanager
def decoding(trunk, arm, ports, queries, jobs, width):
    if arm == "address":
        if any(j.shift or j.swap is not None for j in jobs):
            raise ValueError("Address-only decoding has no row states to displace")
        yield None
        return
    if arm != "return":
        raise ValueError("Unrecognized feedback")
    weights = [
        area(
            t.ids,
            job.page.grid,
            job.layout,
            width,
            True,
            shift=job.shift,
            swap=job.swap,
        )
        for job, t in zip(jobs, queries, strict=True)
    ]
    with Memory(ports, weights, trunk.device).attach(trunk) as mem:
        yield mem


@torch.inference_mode()
def generate(trunk, proc, writer, arm, jobs, *, limit=m.LIMIT, before_feedback=None):
    jobs = list(jobs)
    if (
        not jobs
        or not 1 <= limit <= m.LIMIT
        or trunk.training
        or writer.training
        or writer.law != "split"
    ):
        raise ValueError("Expected a fixed Split writer and valid request")
    writer.ids.check(proc)
    if any(len(j.layout.rows) != len(j.table.rows) for j in jobs):
        raise ValueError("Different row counts")
    pens = [m.Pen(j.table, ids=writer.ids) for j in jobs]
    queries = [form.query(proc, j.question, j.page) for j in jobs]
    args, _, _ = prompt.batch(trunk, queries, device=trunk.device, pad_left=True)
    sizes = torch.as_tensor([len(p.bank.images) for p in pens], device=trunk.device)
    cache = None
    with writer.active(trunk), decoding(
        trunk, arm, writer.ids, queries, jobs, args["input_ids"].shape[1]
    ) as mem:
        for t in range(limit):
            if mem is not None:
                mem.ids = args["input_ids"]
            out = trunk(**args, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            z = writer.readout(trunk, out.last_hidden_state[:, -1], sizes).cpu().numpy()
            values = []
            for i, (p, s) in enumerate(zip(pens, z, strict=True)):
                if p.closed:
                    values.append(prompt.PAD)
                elif t == 0 and jobs[i].forced is not None:
                    values.append(insert(p, jobs[i].forced))
                else:
                    values.append(
                        p.step(
                            s,
                            before_feedback=None
                            if before_feedback is None
                            else lambda j, event, i=i: before_feedback(i, j, event),
                        )
                    )
            if all(p.closed for p in pens):
                break
            args = network.next_input(
                args["attention_mask"],
                args["position_ids"],
                torch.as_tensor(values, device=trunk.device)[:, None],
            )
            del out
    return [p.finish() for p in pens]
