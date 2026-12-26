"""Train the single shared extension once. Never rank intermediate checkpoints."""

import sys
from time import perf_counter
import torch
from safetensors.torch import save, load_file
from research.visual_dialogue import common as c, learn, fit as safe
from research.reading_rotation import precision
from research.twin_print import engine
from . import study as s, learning as l, reenter, first


def main(pin):
    precision.fixed()
    tick = s.begin("fit", True)
    probe = s.read("trial", pin)
    data, meta = l.existing(probe["reentry"])
    bound = probe["bindings"] | s.bind(s.path("trial"), s.R / "fit.py")
    stamp = first.stamp("fit", bound)
    if s.WEIGHTS.exists():
        raise FileExistsError(s.WEIGHTS)
    batches = l.batches(l.lessons(data, meta))
    assert l.summary(batches) == probe["course"]
    checkpoint = s.W / "continuation.pt"
    gpu = {}
    with engine.loaded(gpu, probe["cert"]) as net, reenter.Second(data, meta) as cache:
        u, op = l.init(net)
        assert learn.digest(u.state_dict()) == probe["check"]["initial"]
        rows, attempts = (
            safe.restore(u, op, checkpoint, stamp) if checkpoint.exists() else ([], [])
        )
        attempts.append(dict(resumed=len(rows), cost=None))
        t = perf_counter()
        for k, batch in enumerate(batches[len(rows) :], len(rows) + 1):
            r = l.update(net, cache, batch, u, op, k)
            if k == 1:
                assert r == probe["check"]["first"]
                assert learn.digest(u.state_dict()) == probe["check"]["terminal"]
            rows.append(r)
            if k == 1 or k % 8 == 0 or k == s.STEPS:
                print(
                    "fit",
                    k,
                    round(r["loss"], 4),
                    round(perf_counter() - t, 2),
                    torch.cuda.max_memory_allocated() >> 20,
                    flush=True,
                )
            if k % safe.BEAT == 0:
                attempts[-1]["cost"] = c.cost(tick)
                safe.checkpoint(u, op, rows, attempts, checkpoint, stamp)
        elapsed = perf_counter() - t
        assert len(rows) == s.STEPS
        assert sum(r["sites"] for r in rows) == probe["course"]["labels"]
        assert sum(r["count"] for r in rows) == s.FITTING * 2
        assert all(p.grad is None and not p.requires_grad for p in net.parameters())
        signature = learn.digest(u.state_dict())
        weights = c.install(s.WEIGHTS, lambda f: f.write(save(u.state_dict())))
        assert learn.digest(load_file(s.WEIGHTS)) == signature
        trace = c.rows(s.W / "updates.jsonl.gz", rows)
        attempts[-1]["cost"] = c.cost(tick)
    s.publish(
        "fit",
        tick,
        bound,
        trial=pin,
        reentry=probe["reentry"],
        cert=probe["cert"],
        stamp=stamp,
        gpu=gpu,
        course=probe["course"],
        trainable=probe["trainable"],
        bytes=s.WEIGHTS.stat().st_size,
        weights=weights,
        terminal=signature,
        training_s=elapsed,
        ledger=trace,
        attempts=attempts,
        mean_loss=sum(r["loss"] * r["count"] for r in rows) / (s.FITTING * 2),
        nll=sum(r["nll"] for r in rows),
        correct=sum(r["correct"] for r in rows),
        peak_norm=max(r["norm"] for r in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
