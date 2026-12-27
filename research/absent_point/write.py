"""Generate complete packets, retaining both orders, controls and uncued decisions."""

import sys
from time import perf_counter
from statistics import median
import cv2
import numpy as np
import torch
from equisymbol import point_and_read, white_cuts
from research.point_and_read import write
from research.white_cuts import study as wc
from . import study as s
from .study import p, c


def plans(reservation):
    return (
        ("fresh", s.read("reservation", reservation), s.B),
        ("diagnostic", p.read("reservation", s.PREVIOUS), p.BANK),
    )


def jobs(plan, arm):
    for split, d, base in plan:
        if arm == "previous" and split == "diagnostic":
            continue
        for i, mode, h in write.cases(d):
            yield split, i, mode, h, base


def main(arm, reservation, control, absence):
    assert arm in s.ARMS
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    roots = {"control": s.M / "control", "absence": s.M / "absence", "previous": p.M}
    t, b = s.begin(
        "write-" + arm,
        *(s.path(k) for k in ("reservation", "control", "absence")),
        s.R / "write.py",
        p.path("fit"),
        *write.bindings("compact"),
        wc.R / "study.py",
        "equisymbol/white_cuts.py",
        "equisymbol/visual_dialogue/fragment_page.py",
        *(roots[arm] / k for k in ("reader.json", "reader.safetensors")),
    )
    base = s.read("control", control)
    cand = s.read("absence", absence)
    prev = p.read(
        "compact",
        p.read(
            "sealed", p.read("result", p.read("audit", s.BASELINE)["result"])["sealed"]
        )["pins"]["compact"],
    )
    old = p.read("fit", prev["fit"])
    assert base["data"] == cand["data"] and base["initial"] == cand["initial"]
    assert base["parameters"] == cand["parameters"] == old["parameters"] == 247430
    assert [e["order"] for e in base["history"]] == [
        e["order"] for e in cand["history"]
    ]
    assert s.read("data", cand["data"])["reservation"] == reservation
    assert c.read(s.BANK, s.CUTS)["passed"]
    plan = plans(reservation)
    spec = {"control": base, "absence": cand, "previous": old}[arm]
    before = perf_counter()
    api = point_and_read.Quotes(reader=p.m.Reader.load(roots[arm], pin=spec["package"]))
    load = perf_counter() - before
    folder = s.W / arm
    folder.mkdir()
    outputs = []
    seen = []

    # Keep the actual attention logits of this call, without modifying the result.
    def capture(net, args, returned):
        seen.append(returned[1].detach())

    token = api.reader.net.register_forward_hook(capture)
    start = perf_counter()
    for split, i, side, h, src in jobs(plan, arm):
        key = f"{split}-{i}-{side}"
        raw = c.check(src / f"{i}-{side}.png", h).read_bytes()
        assert not seen
        tick = perf_counter()
        reply = api.ask(white_cuts.photograph(raw))
        elapsed = perf_counter() - tick
        record = seen.pop().numpy()[0].astype(np.float64)
        data = record[:, 0]
        exp = np.exp(data - data.max())
        probs = exp / exp.sum()
        k = int(probs.argmax())
        first = reply.report["focus"]["points"][0]
        assert k == first["frame"] and abs(first["weight"] - probs[k]) < 1e-12
        dest = folder / key
        reply.save(dest)
        outputs.append(
            dict(
                key=key,
                split=split,
                index=i,
                view=side,
                source=h,
                receipt=c.sha(dest / "reply.json"),
                seconds=elapsed,
                margin_mass=float(probs[-1]),
                margin_mode=(k == len(data) - 1),
                displacement=record[-1, 1:].tolist(),
            )
        )
        if len(outputs) % 128 == 0:
            print(arm, len(outputs), round(perf_counter() - start, 2), flush=True)
    token.remove()
    assert not seen and not torch.cuda.is_initialized()
    expected = plan[0][1]["photos"] + (1536 if arm != "previous" else 0)
    assert len(outputs) == expected
    ledger = c.rows(folder / "answers.jsonl.gz", outputs)
    fresh = [r["seconds"] for r in outputs if r["split"] == "fresh"]
    s.publish(
        "write-" + arm,
        t,
        b,
        control=control,
        absence=absence,
        reservation=reservation,
        ledger=ledger,
        all_calls=len(outputs),
        fresh=len(fresh),
        load=load,
        warm=median(fresh[1:]),
        first=fresh[0],
        total=sum(fresh),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
