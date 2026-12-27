"""Emit both duration policies and measure the remaining span commitments."""

import sys
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from equisymbol.reading_length import law
from research.reading_on import course as k, fit, write as shared, release as r
from . import setup, study as z, release
from .study import o, c, s


class Observe:
    def __init__(self, net):
        self.net = net

    def generate(self, basis, x, enc):
        pending = []
        result = self.net.generate(basis, x, enc, pending=pending)
        horizon = law.committed(x, result[:, :, 0].long(), pending)
        err = float((result[:, :, 7] - horizon[:, :, 0]).abs().max())
        assert (
            err < 2.0e-6 and not (horizon[:, :, 1:] > horizon[:, :, :-1] + 1e-12).any()
        )
        # Count the stored strictly positive majority margins. Report close calls.
        self.cert = (horizon > 0.5).sum(-1).tolist()
        self.close = (torch.abs(horizon - 0.5) < 2e-6).sum(-1).tolist()
        return result


def original(pin):
    info = z.read("length", pin)
    control, roster, room, lessons = setup.original(info["parent"])
    pre = z.read("preflight", info["preflight"])
    assert pre["parent"] == info["parent"]
    for key in (
        "roster",
        "reader",
        "examples",
        "decisions",
        "steps",
        "passes",
        "seed",
        "random",
    ):
        assert info[key] == control[key], key
    assert info["shared"] == control["initial"]
    name = "length.safetensors"
    net = setup.load(room, "length", z.file(info, name), info["files"][name])
    assert (
        info["final"] == k.weight_hash(net)
        and k.dimensions(net, room.reader) == info["parameters"]
    )
    probe = lessons.batch(np.arange(4), room.device)
    assert [
        c.digest(a.numpy().tobytes()) for a in fit.recall(net, room, probe)
    ] == info["checksum"]
    return info, roster, room, net


@torch.inference_mode()
def main(pin):
    t, bound = z.begin(
        "write",
        z.R / "write.py",
        o.R / "write.py",
        z.path("length"),
        z.path("preflight"),
        *z.SOURCES,
        *release.INTERNAL,
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    start = s.energy()
    info, roster, room, net = original(pin)
    monitor = Observe(net)
    writers = dict(length=monitor, single=net)
    rows = []
    data = list(r.views(roster))
    elapsed = Counter()
    group = shared.GROUP
    stamp = perf_counter()
    for j in range(0, len(data), group):
        batch = data[j : j + group]
        answer = shared.predict(
            room,
            writers,
            batch,
            elapsed,
            compare=False,
            kwargs=dict(single=dict(short=True)),
        )
        for rec, (key, p, q), advance, close in zip(
            answer, batch, monitor.cert, monitor.close, strict=True
        ):
            full = rec["arms"]["length"]
            n = full["length"]
            # Never count a guarantee beyond a delivery cap.
            full["horizon"] = [min(g, n - i) for i, g in enumerate(advance[:n])]
            full["near"] = sum(close[:n])
            assert (
                len(list(release.restore(rec, key, p, q, room.table, room.lookup))) == 2
            )
            rows.append(rec)
        if j % 200 == 0 or len(rows) == len(data):
            print(
                len(rows),
                "of",
                len(data),
                "views",
                round(perf_counter() - stamp, 3),
                "s",
                flush=True,
            )
    name = "decisions.gz"
    files = {name: c.rows(z.W / name, rows)}
    assert rows == list(z.content(dict(files=files), name))
    all_outputs = [a for rec in rows for a in rec["arms"].values()]
    z.publish(
        "write",
        t,
        bound,
        files=files,
        roster=info["roster"],
        fits=dict(length=pin),
        preflight=info["preflight"],
        presentations=len(rows),
        outputs=len(all_outputs),
        group=group,
        marks=sum(a["length"] for a in all_outputs),
        stops=Counter(a["stop"] for a in all_outputs),
        seconds=elapsed,
        board=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
