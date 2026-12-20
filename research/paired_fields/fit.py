"""Two passes over the same eight presentations with each learning objective."""

import math
import os
import sys
from safetensors.torch import save, load_file
from research.follow_ink import machine as m
from research.follow_ink.fit import checkpoint, check, recover
from . import freeze as f, project as p, learning as l
from .study import E, W, FITS, c, read, begin, close


def weights(name):
    if name not in FITS:
        raise ValueError("Unknown arm")
    return W / (name + ".safetensors")


def per_epoch(rows):
    n = sum(r["labels"] for r in rows)
    return dict(
        decisions=n,
        updates=len(rows),
        nats_per_decision=math.fsum(r["token_nats"] * r["labels"] for r in rows) / n,
        clipped=sum(r["norm"] > 1 for r in rows),
        **{
            name: math.fsum(r[name] for r in rows) / len(rows)
            for name in ("ce", "pair", "hit", "norm")
        },
    )


def order(n):
    sequence = []
    chunks = []
    for pass_id, schedule in enumerate(p.epochs(n)):
        first = len(sequence)
        for i in schedule:
            parts = list(range(i, min(i + f.blocks.STRIDE, n)))
            chunks.append((pass_id, i, len(sequence), parts))
            sequence.extend(parts)
        assert sorted(sequence[first:]) == list(range(n))
    return sequence, chunks


def fit(arm, pin):
    tick = begin(arm, budget=20)
    prefix = read("prefix", pin)
    if f.bound() != prefix["bindings"]:
        raise ValueError("Changed training code")
    out = weights(arm)
    state = W / (arm + ".state")
    record = dict(
        arm=arm,
        bindings=prefix["bindings"],
        prefix=pin,
        projection=prefix["projection"],
        hardware={},
    )
    bank = p.Bank(prefix["projection"])
    steps = bank.steps
    sequence, chunks = order(len(steps))
    summary = bank.meta["schedule"]
    assert summary["groups"] == len(steps) == prefix["steps"]
    with m.restore(record["hardware"]) as trunk:
        model, op = l.create(trunk)
        initial = f.learn.digest(model.state_dict())
        if initial != prefix["initial"]:
            raise ValueError("Initialization changed")
        stamp = [arm, pin, initial, c.digest(str(sequence))]
        rows, attempts = recover(state, model, op, stamp, sequence)
        record.update(
            initial=initial, parameters=sum(v.numel() for v in model.parameters())
        )
        first = m.now()
        attempts.append(
            dict(invocation=os.environ.get("INVOCATION_ID"), skip=len(rows))
        )
        for index, (epoch, base, skip, items) in enumerate(chunks):
            if skip < len(rows):
                continue
            if skip != len(rows):
                raise ValueError("Not a shard boundary")
            name = f.blocks.file(base)
            with f.blocks.reader(
                p.MEM / name,
                prefix["files"][name],
                base,
                steps[base : base + len(items)],
            ) as fd:
                for i in items:
                    stream = (
                        f.recover(fd, trunk, bank, i, j, g)
                        for j, g in enumerate(steps[i])
                    )
                    step = l.update(
                        trunk, model, op, stream, arm, len(rows) + 1, len(sequence)
                    )
                    step.update(batch=i, epoch=epoch)
                    if step["labels"] != sum(
                        len(bank.rows[r]["y"]) for g in steps[i] for r in g
                    ):
                        raise ArithmeticError("Missing supervision")
                    rows.append(step)
            terminal = len(rows) in (len(steps), len(sequence))
            if index % 8 == 7 or terminal or index == 0:
                attempts[-1].update(completed=len(rows), seconds=m.now() - first)
                print(
                    "fit",
                    arm,
                    len(rows),
                    len(sequence),
                    per_epoch(rows[-len(items) :]),
                    attempts[-1]["seconds"],
                    flush=True,
                )
                checkpoint(state, model, op, stamp, rows, attempts)
        check(rows, sequence)
        if len(rows) != len(sequence):
            raise ArithmeticError("Partial fit")
        epochs = [per_epoch(rows[: len(steps)]), per_epoch(rows[len(steps) :])]
        if any(r["decisions"] != summary["decisions"] for r in epochs):
            raise ValueError("Wrong epoch sizes")
        terminal = f.learn.digest(model.state_dict())
        if terminal == initial:
            raise ValueError("Unchanged weights")
        record.update(
            final=terminal, epochs=epochs, attempts=attempts, fit_s=m.now() - first
        )
        if not out.exists():
            buf = save(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.state_dict().items()
                }
            )
            c.install(out, lambda file: file.write(buf))
        if terminal != f.learn.digest(load_file(out)):
            raise ArithmeticError("Different terminal state after serialization")
        record.update(weights=c.sha(out), bytes=out.stat().st_size)
    record["ledger"] = c.rows(E / (arm + ".jsonl.gz"), rows)
    close(arm, tick, **record)


if __name__ == "__main__":
    fit(*sys.argv[1:])
