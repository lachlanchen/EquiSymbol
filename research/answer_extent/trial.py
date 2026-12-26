"""Two first optimizer updates, one long request, no retained adaptation."""

import sys
import torch
from research.visual_dialogue import learn
from research.reading_rotation import precision
from research.twin_print import engine
from . import study as s, learning as l, reenter


def main(pin):
    precision.fixed()
    tick = s.begin("trial", True)
    data, meta = l.existing(pin)
    b = l.binding(meta, s.R / "trial.py")
    batches = l.batches(l.lessons(data, meta))
    summary = l.summary(batches)
    assert summary["steps"] == s.STEPS
    first = s.read("first", meta["first"])
    widest = max((r for b0 in batches for r in b0), key=lambda r: r["width"])
    gpu = {}
    results = []
    with engine.loaded(gpu, first["cert"]) as net, reenter.Second(data, meta) as cache:
        for j in range(2):
            u, op = l.init(net)
            before = learn.digest(u.state_dict())
            record = l.update(net, cache, batches[0], u, op, 1)
            terminal = learn.digest(u.state_dict())
            assert before != terminal
            results.append(dict(initial=before, terminal=terminal, first=record))
            if j == 0:
                del u, op
        assert results[0] == results[1], results
        print("first", results[0], flush=True)
        stress = l.update(net, cache, [widest], u, op, 2)
        params = sum(p.numel() for p in u.parameters())
        assert all(p.grad is None and not p.requires_grad for p in net.parameters())
        print(
            "stress",
            params,
            stress,
            torch.cuda.max_memory_allocated() >> 20,
            flush=True,
        )
    s.publish(
        "trial",
        tick,
        b,
        check=results[0],
        stress=stress,
        trainable=params,
        reset=True,
        gpu=gpu,
        cert=first["cert"],
        reentry=pin,
        course=summary,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
