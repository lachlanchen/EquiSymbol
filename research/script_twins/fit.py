"""Continue the released camera. No retraining of the question reader."""

from hashlib import sha256
import math
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load, load_file
import torch

from equisymbol import line_alphabet as a
from equisymbol.script_twins.vision import Eye
from research.open_reading import camera as prior, lines as source
from research.paired_type import loss, learning
from research.printed_lines import learning as sums
from . import study as s, inventory, reserve, lines, objective
from .study import old, c

N = lines.N
B = source.N
STEPS = 8192
WEIGHTS = prior.WEIGHTS


def orders():
    rng = np.random.default_rng(s.SEED + 2)
    arrays = []
    for offset, size, n in ((0, B, 2), (B, B, 2), (2 * B, N, 6)):
        v = np.concatenate([rng.permutation(size) for _ in range(n)]) + offset
        arrays.append(v.reshape(STEPS, -1))
    order = np.concatenate(arrays, axis=-1).astype("<i4")
    assert order.shape == (STEPS, 96)
    assert np.all(
        [
            (order[:, 0:24] < B).all(),
            ((order[:, 24:48] >= B) & (order[:, 24:48] < 2 * B)).all(),
            (order[:, 48:] >= 2 * B).all(),
        ]
    )
    return order, sha256(order.tobytes()).hexdigest()


def rate(n):
    if not 1 <= n <= STEPS:
        raise ValueError(n)
    if n <= 256:
        return 0.00025 * n / 256
    return 0.00001 + 0.00012 * (1 + math.cos(math.pi * (n - 256) / (STEPS - 256)))


def arrays(doc, parent, split):
    y = np.fromfile(s.file(doc, lines.Y), "<u2").reshape(N, lines.COLS)
    assert lines.check(y, split) == doc["coverage_counts"]
    x = torch.empty((N, a.HEIGHT, a.WIDTH), dtype=torch.uint8, device="cuda")
    with s.file(doc, lines.X).open("rb") as fd:
        for i in range(0, N, 4096):
            data = np.fromfile(fd, "u1", count=4096 * a.HEIGHT * a.WIDTH)
            x[i : i + 4096].copy_(
                torch.from_numpy(data.reshape(4096, a.HEIGHT, a.WIDTH))
            )
        assert not fd.read(1)
    original, targets = prior.load_lines(parent)
    return torch.cat((original, x), 0), np.concatenate((targets, y.astype("i4")))


def first():
    return np.concatenate(
        [
            np.arange(24, dtype="i4") + offset
            for offset in (0, B, 2 * B, 2 * B + lines.READ)
        ]
    )


@torch.inference_mode()
def diagnostic(net, x, y, split):
    net.eval()
    at = first()
    q = x[at]
    p, h = net.read(q)
    nll = loss.objective(p, h, net.refine, objective.encode(y[at], q.device, split))
    v, labels = net(q)
    assert torch.isfinite(nll) and torch.isfinite(v).all()
    pred = labels.cpu().tolist()
    net.train()
    slices = ("english", "simplified", "adapted", "coverage")
    return dict(
        loss=float(nll),
        **{
            k: learning.compare(pred[i : i + 24], y[at[i : i + 24]])
            for k, i in zip(slices, range(0, 96, 24), strict=True)
        },
    )


def initialize(split, parent):
    net = Eye(split)
    missing, extra = net.load_state_dict(
        load_file(old.file(parent, WEIGHTS)), strict=False
    )
    assert sorted(missing) == ["refine.style.bias", "refine.style.weight"] and not extra
    assert learning.parameters(net)["camera"] == parent["parameters"]["camera"] + 193
    return net


@torch.inference_mode()
def restore(net, packed, x, split):
    copy = Eye(split)
    copy.load_state_dict(load(packed), strict=True)
    assert sums.code(copy) == sums.code(net)
    assert all(torch.isfinite(t).all() for t in copy.state_dict().values())
    copy.to(device="cuda", memory_format=torch.channels_last).eval()
    v, j = net.eval()(x)
    w, k = copy(x)
    assert torch.equal(j, k)
    return float((v - w).abs().max())


def main(strips, parent_pin, original):
    t, b = s.begin(
        "camera",
        s.R / "fit.py",
        s.R / "lines.py",
        s.R / "objective.py",
        s.E / "vision.py",
        s.R / "inventory.py",
        s.R / "reserve.py",
        "tests/test_script_twins.py",
        old.R / "camera.py",
        old.R / "lines.py",
        *prior.SOURCE,
        *source.SOURCE,
        *inventory.FILES,
        c.check(s.path("strips"), strips),
        c.check(old.path("camera"), parent_pin),
        c.check(old.path("strips"), original),
        gpu=True,
    )
    board = s.energy.energy()
    doc = s.read("strips", strips)
    parent = old.read("camera", parent_pin)
    assert parent["strips"] == original
    data = old.read("strips", original)
    roster = s.read("reservation", doc["reservation"])
    assert roster["primary"] == data["reservation"] == parent["reservation"]
    forms = inventory.validate(c.read(s.file(roster, reserve.FORMS)))
    split = np.asarray(forms.split, dtype=bool)
    x, y = arrays(doc, data, split)
    sequence, order = orders()
    torch.manual_seed(s.SEED + 3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    net = initialize(split, parent)
    init = sums.code(net)
    net.to(device="cuda", memory_format=torch.channels_last).train()
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=rate(1), weight_decay=0.01, fused=True)
    initial = diagnostic(net, x, y, split)
    history = []
    for block, batch in enumerate(sequence.reshape(8, 1024, 96)):
        clock = perf_counter()
        values = []
        for j, ids in enumerate(batch, 1):
            n = 1024 * block + j
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = rate(n)
            images = x.index_select(0, torch.from_numpy(ids).to("cuda"))
            code = objective.encode(y[ids], x.device, split)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, h = net.read(images)
                aim = loss.objective(p, h, net.refine, code)
            aim.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
            stats = torch.stack([aim.detach(), norm]).cpu().tolist()
            if not np.isfinite(stats).all():
                raise FloatingPointError((n, stats))
            opt.step()
            values.append(stats)
            if n % 256 == 0:
                print(
                    "step",
                    n,
                    round(stats[0], 5),
                    round(c.cost(t)["wall_s"], 2),
                    flush=True,
                )
        diag = diagnostic(net, x, y, split)
        losses, norms = np.asarray(values).T
        print(
            "block",
            block + 1,
            {
                k: round(diag[k]["cer"], 4)
                for k in ("english", "simplified", "adapted", "coverage")
            },
            flush=True,
        )
        history.append(
            dict(
                step=n,
                learning_rate=rate(n),
                fit=diag,
                mean=float(losses.mean()),
                norm_peak=float(norms.max()),
                wall_s=perf_counter() - clock,
            )
        )
    assert n == STEPS and sums.code(net) != init
    assert net.refine.style.weight.norm().item() > 0
    packed = learning.payload(net)
    drift = restore(net, packed, x[first()], split)
    assert drift < 1e-4
    files = {WEIGHTS: c.install(s.W / WEIGHTS, lambda stream: stream.write(packed))}
    s.finish(
        "camera",
        t,
        b,
        board=board,
        files=files,
        original=original,
        parent=parent_pin,
        parent_parameters=parent["parameters"],
        strips=strips,
        reservation=doc["reservation"],
        seed=s.SEED + 3,
        order_seed=s.SEED + 2,
        updates=n,
        draws=int(sequence.size),
        order=order,
        parameters=learning.parameters(net),
        added_floats=sums.parameters(net.refine.style),
        initial_parameters=init,
        terminal_parameters=sums.code(net),
        initial=initial,
        history=history,
        reload_max=drift,
        diagnostics="First 24 practice strips in each group, with both scripts read in their own forms.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
