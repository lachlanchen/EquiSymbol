"""Count distinct tensors after the actual reader consumes a screenshot."""

from pathlib import Path
from types import SimpleNamespace
import sys
from time import perf_counter
import torch

from research.question_desk.probe import retained
from . import study as s, application
from .study import c
from equisymbol import quote_fit


def main(mode, pin):
    assert mode in s.MODES
    stage = mode + "_deployment"
    root = s.W / mode
    benchmark = s.read(mode, pin)
    assert benchmark["verified"]
    data = s.file(benchmark, mode + "/fit.json")
    assert c.sha(data) == benchmark["release"]
    t, b = s.begin(
        stage,
        s.path(mode),
        *s.code(),
        s.R / "storage.py",
        s.R / "application.py",
        "research/answer_transfer/printer.py",
        "research/question_desk/probe.py",
        s.A / "application.md",
        data,
        root / "update.safetensors",
    )
    torch.set_num_threads(1)
    parent = c.read(s.PARENT, s.PIN)
    inputs = list(v for k, _, v, _ in application.article() if k.endswith("-photo"))
    assert len(inputs) == 2
    before = perf_counter()
    model = quote_fit.Reader.load(root, benchmark["release"])
    restore = perf_counter() - before
    assert not hasattr(model.eye, "model")
    assert not any(isinstance(k, quote_fit.law.LowRank) for k in model.net.modules())
    assert all(not p.requires_grad for p in model.net.parameters())
    samples = []
    visits = []
    for j in range(6):
        for i, (page, query) in enumerate(inputs):
            start = perf_counter()
            response, view, cap = model.ask(page, query)
            elapsed = perf_counter() - start
            assert cap is not None and view.photographed
            record = dict(
                page=c.digest(page),
                question=c.digest(query),
                output=c.digest(response.answer.payload),
                original=c.digest(response.source.payload),
                interval=[response.start, response.stop],
            )
            if j == 0:
                samples.append(record)
            else:
                assert samples[i] == record
            visits.append(dict(round=j, question=i, seconds=elapsed))
            del response, view, cap
    shell = SimpleNamespace(system=model.eye.system, model=model.net)
    tensors = retained(shell)
    assert tensors["parameters"]["answer"]["elements"] == sum(
        p.numel() for p in model.net.parameters()
    )
    assert tensors["parameters"]["answer"]["elements"] == 21739942
    active = [*list(parent["files"]), s.PARENT, data, root / "update.safetensors"]
    lengths = {str(k): Path(k).stat().st_size for k in active}
    assert sum(lengths[k] for k in parent["files"]) == parent["bytes"]
    s.finish(
        stage,
        t,
        b,
        verified=True,
        fit=pin,
        samples=samples,
        restore_s=restore,
        visits=visits,
        tensors=tensors,
        assets=lengths,
        bytes_to_restore=sum(lengths.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
