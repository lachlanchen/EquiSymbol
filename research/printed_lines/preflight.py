"""Verify the scheduled objectives on actual training images without retaining weights."""

from time import perf_counter
import sys
import gc
import math

import numpy as np
import torch

from . import study as s, learning as l
from .study import c


def main(pin):
    t, b = s.begin(
        "preflight",
        *l.sources(),
        s.R / "preflight.py",
        c.check(s.path("strips"), pin),
        gpu=True,
    )
    source = s.read("strips", pin)
    board = s.energy.energy()
    x, y = l.arrays(source)
    order, ident = l.order()
    report = {}
    for arm in l.ARMS:
        fit = l.Fit(arm)
        probe = l.diagnostic(fit.network, x, y)
        record = []
        n = 64
        tic = perf_counter()
        images = torch.as_tensor(order[:n].astype(np.int64), device="cuda")
        time = None
        for j, idx in enumerate(images, 1):
            if j == 9:
                time = perf_counter()
            z = fit.step(j, x[idx], y[order[j - 1]])
            record.append(z.tolist())
            if j % 16 == 0:
                print(arm, j, z.tolist(), flush=True)
        elapsed = perf_counter() - tic
        est = (perf_counter() - time) * l.UPDATES / (n - 8)
        endpoint = l.code(fit.network)
        end = l.diagnostic(fit.network, x, y)
        assert endpoint != fit.start and all(
            math.isfinite(q["ctc"]) for q in [probe, end]
        )
        assert all((row[1] > 0 if arm == "predict" else row[1] == 0) for row in record)
        assert l.parameters(fit.network) == sum(
            p.numel() for p in fit.network.parameters() if p.requires_grad
        )
        report[arm] = dict(
            initial=fit.start,
            endpoint=endpoint,
            parameters=l.parameters(fit.network),
            head=l.parameters(fit.head) if fit.head else 0,
            examples=n * l.BATCH,
            seconds=elapsed,
            estimate=est,
            first=probe,
            last=end,
            initial_steps=record[:2],
            tail=record[-2:],
            peak=torch.cuda.max_memory_allocated(),
        )
        print(arm, "estimated", est, "diagnostic", end, flush=True)
        del fit
        gc.collect()
        torch.cuda.empty_cache()
    assert report["lines"]["initial"] == report["predict"]["initial"]
    assert (
        abs(
            report["lines"]["initial_steps"][0][0]
            - report["predict"]["initial_steps"][0][0]
        )
        < 1e-4
    )
    passes = all(k["estimate"] < 6300 and k["peak"] < 22 << 30 for k in report.values())
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=ident,
        release=pin,
        arms=report,
        qualified=passes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
