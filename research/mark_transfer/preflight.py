"""Check grid layout, the inference boundary and both actual optimizer paths on TRAIN."""

from pathlib import Path
import sys

from PIL import Image
import numpy as np
import torch
from equisymbol.document_eye import mark_transfer as m
from equisymbol.visual_dialogue import network as n, reading_field
from research.visual_dialogue import prepare
from . import study as h, learn as u
from .study import s


def placement(proc):
    prepare.address(proc)
    height, width = reading_field.grid((1024, 896), 896)
    assert (height, width) == (28, 32)
    i = np.arange(896).reshape(height, width)
    rgb = np.stack([i // 256, i % 256, (i % 7) * 32], -1).astype(np.uint8)
    pic = Image.fromarray(rgb.repeat(32, axis=0).repeat(32, axis=1))
    pg = reading_field.plane(proc, pic, 896)
    plane = prepare.pack(pg.values).reshape(896, 4, 3, 2, 16, 16)
    expected = torch.as_tensor(rgb.reshape(896, 3))[:, None, :, None, None, None]
    assert torch.equal(plane, expected.expand_as(plane))
    return len(i.flat)


@torch.no_grad()
def boundary(net, models, view, inputs):
    comparisons = {}
    for kind, (system, _) in models.items():
        with system.receive(net.model, view.weights):
            actual = n.full(net.model, inputs).last_hidden_state
        with system.branch.apply_to(net.model):
            split = u.complete(
                net.model, system.modify(view.x, view.weights), view.positions, False
            )
        discrepancy = float((actual - split).abs().max())
        # The full path includes every layer, deep visual inputs and the prefill hook.
        assert torch.equal(actual, split), (kind, discrepancy)
        comparisons[kind] = dict(
            max_error=discrepancy, positions=actual.shape[1], components=actual.numel()
        )
    return comparisons


def long_input(net, models, view):
    measured = {}
    for name, (model, opt) in models.items():
        opt.zero_grad(set_to_none=True)
        loss = u.accumulate(net, model, view, 1, True)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        assert (
            torch.isfinite(loss).all()
            and norm > 0
            and all(p.grad is not None for p in model.parameters())
        )
        measured[name] = dict(
            ce=float(loss[0]),
            norm=float(norm),
            positions=view.x.shape[1],
            labels=len(view.y),
        )
        opt.zero_grad(set_to_none=True)
    return measured


def main(pin):
    t, b = h.start(
        "preflight",
        h.R / "preflight.py",
        Path("research/visual_dialogue/prepare.py"),
        *u.dependencies(),
        gpu=True,
    )
    data = u.Course(pin)
    energy = s.energy()
    with u.opened() as writer, data.open() as album:
        net = writer.net
        active = placement(writer.proc)
        params = u.fresh(net.model, net.device)
        initial = u.status(params)
        assert (
            initial["field"]["parameters"] == initial["image"]["parameters"] + m.WIDTH
        )
        longest = {}
        for i in sorted({data.longest, data.longest_answer}):
            frozen = u.freeze(net, data.compile(writer, album, i))
            longest[str(i)] = long_input(net, params, frozen)
            del frozen
        print("longest passed", torch.cuda.max_memory_allocated(), flush=True)
        updates = []
        for step in (1, 2):
            a = u.now()
            r = u.train_step(writer, params, data, album, step, recompute=True)
            r["seconds"] = u.now() - a
            updates.append(r)
            print(
                "preflight",
                step,
                r["seconds"],
                r["image"]["ce"],
                r["field"]["ce"],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        assert updates[0]["field"]["ce"] == updates[0]["image"]["ce"]
        assert updates[0]["field"]["rms"] > 0
        assert all(
            u.status(params)[k]["digest"] != initial[k]["digest"] for k in u.ARMS
        )
        hit = next(i for i, v in enumerate(data.layout) if v["nonconstant"])
        frozen, inputs = u.freeze(net, data.compile(writer, album, hit), examine=True)
        parity = boundary(net, params, frozen, inputs)
        vector = params["field"][0].modify(frozen.x, frozen.weights)
        changed = (vector != frozen.x).any(-1)
        assert changed.any() and not (changed & (frozen.weights == 0)).any()
        trial_changes = int(changed.sum())
        del params, vector, frozen, inputs
        assert u.status(u.fresh(net.model, net.device)) == initial
        measured = s.measure(energy)
        info = writer.about
    h.publish(
        "preflight",
        t,
        b,
        views=pin,
        initial=initial,
        system=info,
        layout_checked=active,
        longest=longest,
        updates=updates,
        boundary=parity,
        changed_positions=trial_changes,
        reset=True,
        steps=data.steps,
        order=data.order,
        course=data.n,
        labels=data.labels,
        recompute=True,
        measured=measured,
        projected_s=data.steps * updates[-1]["seconds"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
