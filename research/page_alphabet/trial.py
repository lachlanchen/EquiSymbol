"""Two resets of each first update and a stress pass, all discarded."""

import sys
import torch
from safetensors.torch import save, load
from equisymbol.visual_dialogue import page_alphabet as p
from research.ink_prediction import learner
from research.inline_glyphs import prepare as fit
from research.reading_rotation import precision
from research.reading_field import study as d
from research.visual_dialogue import blocks, learn as base, prepare
from . import study as s, project, learn, prefix


def inspect(net, mode, cache, seq, spec):
    with blocks.reader(
        s.CACHE / blocks.file(0), spec["blocks"][0]["block"], 0, seq[: blocks.STRIDE]
    ) as fd:
        writer, op = learn.fresh(net, mode)
        initial = base.digest(writer.state_dict())
        first = learn.step(
            net, writer, op, learn.group(fd, 0, cache.turns, seq[0], net), 1
        )
        sig = base.digest(writer.state_dict())
        assert sig != initial
        data = save(writer.state_dict())
        del writer, op
        writer, op = learn.fresh(net, mode)
        assert base.digest(writer.state_dict()) == initial
        retry = learn.step(
            net, writer, op, learn.group(fd, 0, cache.turns, seq[0], net), 1
        )
        if first != retry or base.digest(writer.state_dict()) != sig:
            raise ArithmeticError("Unrepeatable initial update")
        writer.load_state_dict(load(data), strict=True)
        assert base.digest(writer.state_dict()) == sig
    i = max(
        range(len(seq)), key=lambda i: max(prefix.size(g, cache.turns) for g in seq[i])
    )
    k = i // blocks.STRIDE * blocks.STRIDE
    with blocks.reader(
        s.CACHE / blocks.file(k),
        spec["blocks"][k // blocks.STRIDE]["block"],
        k,
        seq[k : k + blocks.STRIDE],
    ) as fd:
        stress = learn.step(
            net, writer, op, learn.group(fd, i, cache.turns, seq[i], net), 2
        )
    assert all(a.grad is None and not a.requires_grad for a in net.parameters())
    return dict(
        mode=mode,
        initial=initial,
        first=first,
        terminal=sig,
        identical=True,
        stress=stress,
        stress_step=i,
        trainable=sum(a.numel() for a in writer.parameters()),
        discarded=True,
    )


def main(pin):
    precision.fixed()
    start = s.begin("trial", True)
    spec = s.read("prefix", pin)
    bound = spec["bindings"] | s.bind(
        s.R / "learn.py", s.R / "trial.py", s.path("prefix")
    )
    gpu = {}
    with fit.Data(s.PLANES) as cache, d.restore("8b", gpu) as (net, proc):
        prepare.address(proc)
        resident = learner.suffix_only(net)
        seq, order = project.order(cache.turns)
        assert spec["order"] == order
        checks = {k: inspect(net, k, cache, seq, spec) for k in p.MODES}
        assert checks["index"]["initial"] == checks["page"]["initial"]
        assert checks["index"]["trainable"] == checks["page"]["trainable"]
        print(
            "training probes",
            checks["index"]["trainable"],
            torch.cuda.max_memory_allocated() >> 20,
            flush=True,
        )
    s.publish(
        "trial",
        start,
        bound,
        checks=checks,
        prefix=pin,
        order=order,
        gpu=gpu,
        resident=resident,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
