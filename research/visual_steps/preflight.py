"""Disposable training initialization. Check CUDA feedback before any timed panel."""

import resource
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

import torch
from equisymbol.continuation import History
from research.stream_legend import sha, read, write
from . import inputs as box
from .inputs import steps, user, c, free


def cost(root, t):
    out = c.src.receipt(root, t)
    out.update(
        device=torch.cuda.get_device_name(),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    assert out["swap_bytes"] == 0 and out["seconds"] <= 5400 and out["allocated"] < 19 * 2**30
    return out


def reply(answer):
    record = answer.reply
    table = record.trace["reading"]
    events = record.trace["events"]
    arrays = dict(
        action=[
            {k: x for k, x in row.items() if k not in ("logp", "address", "next_bound")}
            for row in events
        ],
        stop=record.stop,
        history=record.trace["boundaries"],
        source=answer.question.original.visual.fingerprint,
        working=answer.question.working.visual.fingerprint,
        evidence=answer.evidence.fingerprint,
        ink=answer.visual.fingerprint,
        places=[p.record() for p in answer.citations],
        covered=list(record.projection.cells),
        spelling=list(table.names),
        routes=list(table.routes),
        string=table.project(),
    )
    numeric = dict(
        event=[
            {k: x for k, x in row.items() if k in ("logp", "address", "next_bound")} for row in events
        ],
        reading=list(table.probabilities),
    )
    return dict(fields=arrays, scores=numeric)


def single(owner, k, *, capture=True):
    core = k.writer.writer
    control = core.model.choose
    question = ("Where did the boat stop?", "The boat stopped by the bridge.")
    q = k.prepare(*question)
    fast = steps.recorded(k, capture=capture, sizes=(256, 1024, 4096))
    program = fast.writer.writer
    prefix = History(k.prepare("port").working.visual.strip_labels(), (4, "lookup"))
    edit = prefix.replace(0, k.prepare("G").working.cells[0].anonymous())
    assert edit.visual != prefix.visual
    default = control.bias.detach().clone()
    pen = steps.body
    cases = []
    for index in [None, pen.DRAW, pen.LIFT, pen.FIND, pen.BREAK, pen.HALT]:
        control.bias.copy_(default)
        if index is not None:
            control.bias[index] += 200
        for h in (None, prefix, edit):
            orig = k(q, history=h, maximum=8)
            current = fast(q, history=h, maximum=8)
            a, b = reply(orig), reply(current)
            assert orig.visual == current.visual and a["fields"] == b["fields"]
            if index is not None:
                assert orig.reply.trace["events"][0]["verb"] == index
            diff = 0.0
            for u, v in zip(a["scores"]["event"], b["scores"]["event"], strict=True):
                assert u.keys() == v.keys()
                diff = max(diff, *(abs(u[name] - v[name]) for name in u))
            cases.append(
                dict(
                    force=index,
                    events=len(a["fields"]["action"]),
                    ink=a["fields"]["ink"],
                    maximum_change=diff,
                )
            )
    control.bias.copy_(default)
    assert owner.world == 1 and len(cases) == 18
    return dict(
        agree=True, checks=cases, queries=program.counts(), additional_arrays=program.state_bytes()
    )


def main(rule, trial):
    t = perf_counter()
    root = c.src.bounds(20, True)
    if (
        box.PREFLIGHT.exists()
        or not __debug__
        or rule != box.PLAN
        or sha(c.e.TRIAL) != trial
        or trial != box.TRIAL
    ):
        raise ValueError("Require registered initialization in an unused directory")
    free.original.numerical()
    with c.old.job(0.72) as owner, TemporaryDirectory(dir=".local") as tmp:
        energy = c.old.energy(owner.gpus)
        torch.manual_seed(c.e.SEED)
        network, teacher, _ = c.e.initial("cpu", read(c.e.TRIAL)["meta"])
        w = Path(tmp) / "initial"
        w.write_bytes(c.e.pen.pack(network))
        del network, teacher
        with torch.inference_mode():
            pin = sha(w)
            args = user.parser().parse_args(
                [
                    "--writer",
                    str(w),
                    "--sha256",
                    pin,
                    "--device",
                    "cuda",
                    "--output",
                    str(Path(tmp) / "demo"),
                ]
            )
            model = user.restore(args)
            test = single(owner, model)
        torch.cuda.synchronize()
        out = dict(
            runtime=box.bind(),
            program=sha(__file__),
            trial=trial,
            initial=pin,
            **test,
            energy=[energy, c.old.energy(owner.gpus)],
            cost=cost(root, t),
        )
        write(box.PREFLIGHT, out)
        print("terminal", sha(box.PREFLIGHT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
