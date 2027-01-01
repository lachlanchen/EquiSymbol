"""Optimize the coarse and extension paths together, with both freshly initialized."""

import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol import line_alphabet as a, paired_type as pair, visual_grid as g
from research.paired_type import learning as prior
from research.printed_lines import learning as sums

from . import study as s, lines
from .study import c

WEIGHTS = "eye.safetensors"
SOURCE = [
    "research/printed_lines/learning.py",
    "research/paired_type/learning.py",
    "research/paired_type/loss.py",
    "equisymbol/paired_type.py",
    "equisymbol/line_encoder.py",
]
N = lines.N


class Fresh:
    def __init__(self):
        torch.manual_seed(s.SEED + 3)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.net = pair.Eye("pair")
        self.initial = sums.code(self.net)
        self.net.to(device="cuda", memory_format=torch.channels_last).train()
        self.params = list(self.net.parameters())
        self.opt = torch.optim.AdamW(
            self.params, lr=prior.rate(1), weight_decay=0.01, fused=True
        )

    # Only the update rule is shared. In particular, Fit.__init__ must
    # never be called here. It loads a previous English-only camera.
    step = prior.Fit.step


def load_lines(doc):
    y = np.fromfile(s.file(doc, lines.Y), "<u2").reshape(2 * N, lines.COLS)
    lines.check(y)
    x = torch.empty((2 * N, a.HEIGHT, a.WIDTH), dtype=torch.uint8, device="cuda")
    per = a.HEIGHT * a.WIDTH
    with s.file(doc, lines.X).open("rb") as fd:
        for start in range(0, 2 * N, 4096):
            data = np.fromfile(fd, "u1", count=4096 * per).reshape(
                4096, a.HEIGHT, a.WIDTH
            )
            x[start : start + 4096].copy_(torch.from_numpy(data))
        assert fd.read(1) == b""
    return x, y.astype("i4")


def main(pin):
    t, b = s.begin(
        "camera",
        s.R / "camera.py",
        s.R / "lines.py",
        *SOURCE,
        *lines.SOURCE,
        c.check(s.path("strips"), pin),
        gpu=True,
    )
    board = s.energy.energy()
    data = s.read("strips", pin)
    x, y = load_lines(data)
    sequence, order = prior.order()
    assert sequence.shape == (24576, 96) and N == 98304
    owner = Fresh()
    history = []
    initial = prior.diagnostic(owner.net, x, y)
    for n, epoch in enumerate(sequence.reshape(12, -1, 96), 1):
        clock = perf_counter()
        values = []
        for j, at in enumerate(epoch, 1):
            step = (n - 1) * len(epoch) + j
            batch = torch.from_numpy(at).to("cuda")
            values.append(owner.step(step, x.index_select(0, batch), y[at]))
            if step % 512 == 0:
                print(
                    "step",
                    step,
                    round(float(values[-1][0]), 5),
                    round(c.cost(t)["wall_s"], 2),
                    flush=True,
                )
        loss, gradient = np.asarray(values).T
        diagnostic = prior.diagnostic(owner.net, x, y)
        history.append(
            dict(
                epoch=n,
                step=step,
                mean=float(loss.mean()),
                last=float(loss[-1]),
                norm_peak=float(gradient.max()),
                fit=diagnostic,
                wall_s=perf_counter() - clock,
            )
        )
        print(
            n,
            [
                (k, round(diagnostic[k]["cer"], 4))
                for k in ("english", "chinese", "balanced")
            ],
            flush=True,
        )
    assert sums.code(owner.net) != owner.initial
    packed = prior.payload(owner.net)
    error = prior.restore("pair", packed, owner.net, x[prior.section()])
    assert error < 1e-4
    files = {WEIGHTS: c.install(s.W / WEIGHTS, lambda f: f.write(packed))}
    s.finish(
        "camera",
        t,
        b,
        board=board,
        strips=pin,
        reservation=data["reservation"],
        files=files,
        seed=s.SEED + 3,
        updates=step,
        draws=int(sequence.size),
        schedule=order,
        order_seed=prior.RNG + 1,
        parameters=prior.parameters(owner.net),
        initial_parameters=owner.initial,
        terminal_parameters=sums.code(owner.net),
        initial=initial,
        epochs=history,
        reload_max=error,
        shape=[g.ROWS, g.COLS],
        coarse=g.EXT + 1,
        diagnostics="First 32 English training lines, first 32 Chinese training lines and first 32 shuffled extension training lines. No development measurement.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
