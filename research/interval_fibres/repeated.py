"""Second traversal, preserving the first traversal's update code and export criterion."""

from __future__ import annotations
from copy import deepcopy
import sys
from time import perf_counter
from . import study as s, recover
from .train import (
    torch,
    c,
    m,
    machine,
    job,
    Course,
    Prior,
    LANGUAGE,
    signature,
    optimizer,
    select,
    conservation,
    step,
    summarize,
    export,
    context,
)
from equisymbol import interval_numerics as strict


def verify(diagnosis, trial):
    r = c.read(recover.RECEIPT, diagnosis)
    c.verify(r["bindings"])
    c.check(recover.EVIDENCE, recover.BEFORE)
    if not (
        r["stage"] == "diagnosis"
        and r["repeatable"]
        and r["trained_only"]
        and r["bindings"][str(s.path("trial"))] == trial
        and r["original"]["file"] == recover.BEFORE
    ):
        raise ValueError("Export replay did not qualify")
    if any((s.W / (k + ".safetensors")).exists() for k in m.MODES):
        raise FileExistsError("Preserve the earlier weights")


def run(diagnosis, transfer, trial):
    strict.prepare()
    mode = "fit"
    full = True
    t = s.start(mode)
    verify(diagnosis, trial)
    ref, b = s.read("transfer", transfer)
    old, b = s.read("trial", trial)
    assert b[str(s.path("transfer"))] == transfer and old["reset"] and old["complete"]
    b.update(
        s.bind(
            s.R / "train.py",
            s.R / "recover.py",
            s.R / "repeated.py",
            recover.RECEIPT,
            s.A / "repeat.md",
            s.P / "interval_numerics.py",
            "research/stream_runtime.py",
            "research/follow_ink/machine.py",
        )
    )
    assert b[str(recover.RECEIPT)] == diagnosis
    with job(0.94) as owner:
        assert owner.gpus == (0,)
        start = machine.sample(0)
        p = Prior.load(s.STOCK / "embedding.npy", device=owner.device)
        assert not any(v.requires_grad for v in p.parameters())
        assert sum(x.numel() for x in p.parameters()) == ref["projected"]
        torch.manual_seed(s.SEED)
        one = m.CutReader().to(owner.device)
        nets = [one, deepcopy(one)]
        initial = signature(one)
        assert signature(nets[1]) == initial
        if full:
            assert initial == old["initial"]
        trainable = sum(v.numel() for v in one.parameters())
        opts = [optimizer(net) for net in nets]
        lang = torch.tensor(LANGUAGE, device=owner.device)
        ds = Course(s.INITIAL, owner.device)
        assert ds.roster["orders"][0] == ref["order"] and ds.length == ref["steps"]
        picks = select(ds)
        assert (
            max(len(ds.plan[i].ids) * ds.plan[i].tokens for i in picks)
            == ref["maximum_tokens"]
        )
        assert max(ds.plan[i].pairs for i in picks) > 0
        print(
            "reset shapes", picks, "trainable per law", trainable, initial, flush=True
        )
        order = range(ds.length) if full else picks
        steps, logs, tests = [], [], {}
        count = pair = 0
        torch.cuda.synchronize()
        launch = perf_counter()
        for j, i in enumerate(order):
            pack = ds.plan[i]
            if not full:
                tests[str(i)] = conservation(ds[i][0], one.eval(), p)
            one.train()
            r = step(i, ds, p, nets, opts, lang, extra=j == 0)
            steps.append(r)
            count += len(pack.ids)
            pair += pack.pairs
            if (
                (j + 1) % 500 == 0
                or j + 1 == len(order)
                or not full
                or j + 1 in (10, 100)
            ):
                v = summarize(steps[-min(j + 1, 500) :])
                elapsed = perf_counter() - launch
                logs.append(
                    dict(completed=j + 1, questions=count, seconds=elapsed, recent=v)
                )
                print(
                    mode,
                    j + 1,
                    count,
                    round(elapsed, 2),
                    *[round(v[k]["mean_loss"], 5) for k in m.MODES],
                    flush=True,
                )
        totals = summarize(steps)
        if full:
            assert (
                totals["cells"] == ds.roster["glyphs"] and totals["runs"] == ref["runs"]
            )
            assert count == ref["samples"] and pair == ref["pairs"]
        else:
            assert len(picks) >= 3 and count > 0 and pair > 0
        assert all(
            int(st["step"].item()) == len(order)
            for opt in opts
            for st in opt.state.values()
        )
        assert all(
            len(opt.state) == len(list(net.parameters()))
            for opt, net in zip(opts, nets, strict=True)
        )
        # Check both exports in memory with the unchanged score tolerance,
        # before writing either final model. No further optimizer steps.
        files = {}
        measured = ds[picks[0]][0]
        with strict.scores():
            repeat = [
                export(net, name, False, measured, p)
                for name, net in zip(m.MODES, nets, strict=True)
            ]
        for k, net in zip(m.MODES, nets, strict=True):
            with strict.scores():
                files[k] = export(net, k, full, measured, p)
                assert files[k]["signature"] == repeat[len(files) - 1]["signature"]
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    with torch.autocast("cuda", enabled=False):
                        data = context(p, measured)
                    a = net(measured, *data)
                    z = net(measured, *data)
                assert all(torch.equal(x, y) for x, y in zip(a, z, strict=True))
            assert (
                files[k]["signature"] != initial and files[k]["gradients"] == trainable
            )
        assert files["conserve"]["signature"] != files["flat"]["signature"]
        torch.cuda.synchronize()
        gpu = owner.usage()
        end = machine.sample(0)
    s.save(
        mode,
        t,
        b,
        complete=True,
        repeat_of=diagnosis,
        repeatable=True,
        deterministic_scoring=True,
        reset=not full,
        seed=s.SEED,
        questions=count,
        pairs=pair,
        steps=len(steps),
        total_steps=ds.length,
        order=ref["order"],
        tests=tests,
        sample=picks,
        initial=initial,
        trainable_per_law=trainable,
        fixed=ref["projected"],
        files=files,
        totals=totals,
        seconds=elapsed,
        updates=logs,
        board=[start, end],
        joules=machine.consumed(start, end),
        gpu=gpu,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
