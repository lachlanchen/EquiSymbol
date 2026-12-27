"""Use the card lease in open_model, which already sets the allocator to 94%."""

import sys
from time import perf_counter
from statistics import median
import torch
import cv2

from equisymbol import language, named_forms
from research.train_stream_corpus import energy
from . import study as s
from .study import c
from .write import HORSE, bindings, call, cases


def main(arm, pin):
    assert arm == "original"
    t, b = s.begin(
        arm,
        *bindings(arm),
        s.R / "on_card.py",
        s.A / "before_open.log",
        "research/stream_runtime.py",
        "equisymbol/sightline.py",
        gpu=True,
    )
    fit = s.read("fit", pin)
    a = s.read("data", fit["data"])
    plan = s.read("reservation", a["reservation"])
    folder = s.W / arm
    folder.mkdir()
    jobs = list(cases(plan))
    assert len(jobs) == len(plan["people"]) * 16
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    start = energy([0])
    opening = perf_counter()
    with language.open_model() as model:
        assert not model.about["shelf"]
        api = named_forms.Quotes()
        backing = dict(
            weights=model.about["parameters"],
            revision=model.about["revision"],
            backbone=model.about["backbone"],
        )
        torch.cuda.synchronize()
        load = perf_counter() - opening
        rows = []
        tick = perf_counter()
        for idx, (n, side, h) in enumerate(jobs):
            path = s.BANK / f"{n}-{side}.png"
            src = c.check(path, h).read_bytes()
            tag = f"{n}-{side}"
            rows.append(dict(**call(api, model, src, tag, folder / tag), source=h))
            if len(rows) % 64 == 0:
                print(
                    arm,
                    len(rows),
                    len(jobs),
                    round(perf_counter() - tick, 2),
                    flush=True,
                )
        batch = perf_counter() - tick
        cold = call(api, model, HORSE, "horse", folder / "horse")
        peak = torch.cuda.max_memory_allocated()
    stop = energy([0])
    ledger = c.rows(folder / "timing.jsonl.gz", rows)
    times = [x["seconds"] for x in rows]
    s.publish(
        arm,
        t,
        b,
        fit=pin,
        reservation=a["reservation"],
        model=backing,
        load=load,
        first=times[0],
        warm=median(times[1:]),
        batch_wall=batch,
        batch_inference=sum(times),
        observations=len(rows),
        ledger=ledger,
        example=cold,
        peak=peak,
        samples=[start, stop],
        joules=s.prior.money(start, stop),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
