"""Train and independently restore the final states. No outcome data here."""

import gc
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save

from . import study as s, learning as a
from .study import c
from .learning import l, prior, source


def admission(pin):
    clock, bind = s.begin("preflight", *a.dependencies(), gpu=True)
    board = s.energy.energy()
    assert s.UNKNOWN == a.model.UNKNOWN and __debug__
    lessons, steps, config = a.arrange(pin)
    print(config, flush=True)
    probes = a.validate(lessons, steps)
    checks = {}
    for arm in s.ARMS:
        net, teachers = a.setup(arm)
        before = source.signature(net)
        params = prior.parameters(net)
        if not checks:
            initial, shape = before, params
        assert initial == before and params == shape
        if arm == "full":
            exact = a.conserve(net, teachers, lessons, probes)
        opt = l.optimizer(net)
        report = []
        for z, meta in probes:
            result = a.update(
                net, teachers, opt, lessons, z, len(steps) // 4, len(steps), arm
            )
            assert torch.isfinite(result).all() and result[3].item() > 0
            report.append(dict(values=result.tolist(), **meta))
            assert not net.extend[-1].weight.grad[l.attn.WORDS :].any()
        assert source.signature(net) != before
        assert all(any(r["missing"] for r in report if r["part"] == k) for k in (0, 1))
        checks[arm] = report
        del opt, net, teachers
        gc.collect()
        torch.cuda.empty_cache()
    assert source.signature(a.setup("warm", "cpu")[0]) == initial
    s.finish(
        "preflight",
        clock,
        bind,
        board=board,
        course=pin,
        initial=initial,
        parameters=shape,
        checks=checks,
        normalization=exact,
        plan=config,
        verified=True,
    )


def fit(pin, arm, *previous):
    assert __debug__ and arm in s.ARMS
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    for name, digest in zip(s.ARMS[: s.ARMS.index(arm)], previous, strict=True):
        control = s.read(name, digest)
        assert control["verified"] and control["preflight"] == pin
        assert control["plan"] == pre["plan"] and control["initial"] == pre["initial"]
        for k in control["files"]:
            s.file(control, k)
        links.append(s.path(name))
    clock, bind = s.begin(arm, *a.dependencies(), *links, gpu=True)
    board = s.energy.energy()
    lessons, steps, cfg = a.arrange(pre["course"])
    assert cfg == pre["plan"]
    net, teachers = a.setup(arm)
    assert (
        source.signature(net) == pre["initial"]
        and prior.parameters(net) == pre["parameters"]
    )
    opt = l.optimizer(net)
    trace = arm + "-loss.npy"
    name = arm + ".safetensors"
    assert all(not (s.W / k).exists() for k in (trace, name))
    log = torch.empty((len(steps), 7), device="cuda")
    visits = [np.zeros(y.n, dtype="i4") for y in lessons]
    torch.cuda.synchronize()
    begin = perf_counter()
    first = count = 0
    for i, z in enumerate(steps):
        log[i] = a.update(net, teachers, opt, lessons, z, i, len(steps), arm)
        visits[z.part][z.block.live] += 1
        count += len(z.block.live)
        if i == 0 or not (i + 1) % 512 or i + 1 == len(steps):
            values = log[first : i + 1].cpu().numpy()
            assert np.isfinite(values).all() and (values[:, 3] > 0).all()
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - begin, 2),
                round(float(values[:, 0].sum()) / count, 5),
                round(float(values[:, 3].max()), 4),
                flush=True,
            )
            first = i + 1
            count = 0
    torch.cuda.synchronize()
    elapsed = perf_counter() - begin
    assert all(np.all(v == a.EPOCHS) for v in visits)
    table = log.cpu().numpy()
    assert np.isfinite(table).all() and all(
        torch.isfinite(v).all() for v in net.parameters()
    )
    before = source.signature(net)
    assert before != pre["initial"]
    net.eval().cpu()
    files = {
        trace: c.install(s.W / trace, lambda f: np.save(f, table, allow_pickle=False)),
        name: c.install(s.W / name, lambda f: f.write(save(net.state_dict()))),
    }
    check = l.initial("cpu").eval()
    check.load_state_dict(load_file(str(c.check(s.W / name, files[name]))), strict=True)
    assert source.signature(check) == before
    restored = []
    with torch.inference_mode():
        for chapter in lessons:
            (field, limits), _ = chapter.read(chapter.batch([0]))
            page = l.m.Field(*(v.cpu() for v in field))
            left = l.attn.summary(net(page, limits.cpu()))
            right = l.attn.summary(check(page, limits.cpu()))
            assert torch.isfinite(left).all() and torch.equal(left, right)
            restored.append(c.digest(right.numpy().tobytes()))
    offset = 0
    reports = []
    for length in cfg["steps"]:
        source_id = np.asarray([z.part for z in steps[offset : offset + length]])
        block = table[offset : offset + length]
        reports.append(
            [
                dict(
                    means=(
                        block[source_id == j, :3].sum(0, dtype="f8") / chapter.n
                    ).tolist(),
                    grad_peak=float(block[source_id == j, 3].max()),
                    transfer=(
                        block[source_id == j, 5:].sum(0, dtype="f8") / chapter.n
                    ).tolist(),
                )
                for j, chapter in enumerate(lessons)
            ]
        )
        offset += length
    assert offset == len(steps)
    s.finish(
        arm,
        clock,
        bind,
        board=board,
        course=pre["course"],
        preflight=pin,
        previous=list(previous),
        files=files,
        initial=pre["initial"],
        terminal=before,
        plan=cfg,
        parameters=pre["parameters"],
        teachers=[]
        if not teachers
        else [sum(p.numel() for p in v.parameters()) for v in teachers],
        trace=[
            "supervised",
            "attention",
            "script",
            "gradient",
            "loss",
            "branch",
            "address",
        ],
        seconds=elapsed,
        visits=[int(v.sum()) for v in visits],
        restored=restored,
        epochs=reports,
        verified=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        admission(sys.argv[1])
    else:
        fit(*sys.argv[1:])
