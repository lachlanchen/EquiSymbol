"""Verify causality, vision reuse and the full optimizer on real training views."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
from equisymbol.visual_dialogue import network, prompt
from research.follow_ink import machine as m, freeze as lower
from research.visual_dialogue import blocks, learn
from . import project as p, learning as l
from .reuse import Images
from .study import R, pages, begin, close, read, plan, FITS, STORE

recover = lower.recover


def bound():
    return plan(
        *m.FILES,
        pages.R / "freeze.py",
        pages.R / "fit.py",
        R / "project.py",
        R / "fit.py",
        R / "messages.py",
        R / "freeze.py",
        R / "learning.py",
        R / "reuse.py",
    )


@torch.no_grad()
def check(trunk, model, bank, index):
    images = Images(trunk)
    results = []
    for group in bank.steps[index]:
        rows = [bank.rows[i] for i in group]
        args, q, y = lower.prepared(trunk, bank, group)
        x = network.encode(trunk, args)
        coupled = images.encode(args)
        if not torch.equal(x, coupled):
            raise ArithmeticError("Reusing the visual stack changed frozen features")
        reference = network.full(trunk, args).last_hidden_state
        with model.apply_to(trunk):
            h = network.complete(trunk, coupled, args["position_ids"])
            if not torch.equal(h, reference):
                raise ArithmeticError("Splitting the model changed states")
            altered = {**args, "input_ids": args["input_ids"].clone()}
            modified = 0
            for j, start in enumerate(q):
                values = altered["input_ids"][j, start : start + len(y[j]) - 1]
                values.add_(19).remainder_(prompt.PAD)
                modified += values.numel()
            assert (
                modified == int((altered["input_ids"] != args["input_ids"]).sum()) > 0
            )
            # Run an independent full vision pass with every answer token changed.
            changed = network.full(trunk, altered).last_hidden_state
        if not torch.equal(l.first(h, rows), l.first(changed, rows)):
            raise ArithmeticError("Future answer visible in first decision")
        results.append(dict(first_row=group[0], positions=x.shape[1], changed=modified))
    if (images.hits, images.misses) != (2, 2):
        raise ArithmeticError("Incorrect number of reusable visual projections")
    return dict(batches=results, hits=images.hits, misses=images.misses, identical=True)


def exercise(trunk, model, op, bank, arm, idx, step):
    with TemporaryDirectory(dir=STORE) as tmp:
        tensors = {}
        one = bank.steps[idx]
        seen = Images(trunk)
        for j, g in enumerate(one):
            blocks.add(tensors, 0, j, g, seen.batch(bank, g))
        path = Path(tmp) / blocks.file(0)
        stat = blocks.export(path, tensors, 0, [one])
        del tensors, seen
        with blocks.reader(path, stat, 0, [one]) as f:
            run = (recover(f, trunk, bank, 0, j, g) for j, g in enumerate(one))
            result = l.update(trunk, model, op, run, arm, step, 2 * len(bank.steps))
        if not all(
            v.grad is not None and torch.isfinite(v.grad).all()
            for v in model.parameters()
        ):
            raise ArithmeticError("Missing gradient")
        return result


def trial(pin):
    tick = begin("trial", 20)
    hardware = {}
    bindings = bound()
    with p.Bank(pin) as bank, m.restore(hardware) as trunk:
        model, op = l.create(trunk)
        start = learn.digest(model.state_dict())
        n = sum(v.numel() for v in model.parameters())
        assert n == 1556480
        wanted = bank.meta["schedule"]["trial"]
        checks = [check(trunk, model, bank, k) for k in wanted]
        del model, op
        trials = {}
        for arm in FITS:
            model, op = l.create(trunk)
            if learn.digest(model.state_dict()) != start:
                raise ArithmeticError("Changed seed")
            rows = [
                exercise(trunk, model, op, bank, arm, idx, j + 1)
                for j, idx in enumerate(wanted)
            ]
            trials[arm] = dict(steps=rows, post=learn.digest(model.state_dict()))
            del model, op
        if trials["answer"]["post"] == trials["match"]["post"] or any(
            r["post"] == start for r in trials.values()
        ):
            raise ArithmeticError("Both objective variants must update the parameters")
    close(
        "trial",
        tick,
        bindings=bindings,
        projection=pin,
        checks=checks,
        start=start,
        trials=trials,
        parameters=n,
        discarded=True,
        hardware=hardware,
    )


def prefix(pin):
    tick = begin("prefix", budget=20)
    if p.MEM.exists():
        raise FileExistsError(p.MEM)
    pre = read("trial", pin)
    if bound() != pre["bindings"] or not pre["discarded"]:
        raise ValueError("Repeat preflight before using changed code")
    record = dict(
        bindings=pre["bindings"],
        trial=pin,
        projection=pre["projection"],
        hardware={},
        initial=pre["start"],
    )
    count = Counter()
    files = {}
    hits = misses = 0
    with p.Bank(pre["projection"]) as bank, m.restore(record["hardware"]) as trunk:
        t0 = m.now()
        p.MEM.mkdir(parents=True)
        steps = bank.steps
        for first in range(0, len(steps), blocks.STRIDE):
            part = steps[first : first + blocks.STRIDE]
            book = {}
            for i, step in enumerate(part, first):
                cache = Images(trunk)
                for j, g in enumerate(step):
                    values = cache.batch(bank, g)
                    blocks.add(book, i, j, g, values)
                    x = values[0]
                    count.update(
                        dict(
                            positions=x.size(0) * x.size(1),
                            decisions=sum(map(len, values[-1])),
                            requests=x.size(0),
                        )
                    )
                    del values, x
                hits += cache.hits
                misses += cache.misses
                del cache
            name = blocks.file(first)
            out = blocks.export(p.MEM / name, book, first, part)
            count.update(bytes=out["bytes"])
            files[name] = out
            del book
            if first % 64 == 0 or first + len(part) == len(steps):
                print(
                    first + len(part),
                    len(steps),
                    dict(count),
                    round(m.now() - t0, 2),
                    flush=True,
                )
        stats = bank.meta["schedule"]
        if (
            count["positions"] != stats["positions"]
            or count["decisions"] != stats["decisions"]
            or count["requests"] != len(bank.rows)
        ):
            raise ValueError("Incorrect cache coverage")
        record.update(
            files=files,
            summary=count,
            visual=dict(hits=hits, misses=misses),
            steps=len(steps),
            encoding_s=m.now() - t0,
        )
    close("prefix", tick, **record)


if __name__ == "__main__":
    {"trial": trial, "prefix": prefix}[sys.argv[1]](sys.argv[2])
