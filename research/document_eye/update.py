"""Fit the two conditions and verify the actual last checkpoint on both views."""

from time import perf_counter
import hashlib
import sys
import numpy as np
from safetensors.torch import save
import torch
from . import learner as u, pathways as p, study as z
from .study import c, s


def detail(session, training, epoch, step, when, buffers):
    x = torch.stack(buffers).double().cpu().numpy()
    if not np.isfinite(x).all():
        raise FloatingPointError("Unexpected training values")
    metrics = {k: float(v) for k, v in zip(u.METRICS, x.mean(0), strict=True)}
    peak = torch.cuda.max_memory_allocated()
    data = dict(
        epoch=epoch,
        step=step,
        mean=metrics,
        max_norm=float(x[:, -1].max()),
        rate=[float(g["lr"]) for g in session.opt.param_groups],
        elapsed=perf_counter() - when,
        peak=peak,
    )
    print(
        training,
        step,
        "avg",
        *[round(metrics[k], 5) for k in u.METRICS[:5]],
        round(data["elapsed"], 2),
        "s",
        peak >> 20,
        "MiB",
        flush=True,
    )
    buffers.clear()
    return data


def totals(org, learned):
    return dict(
        trainable=int(sum(x.numel() for x in learned.parameters)),
        predictor=int(sum(x.numel() for x in learned.expert.parameters()))
        if learned.teacher is not None
        else 0,
        teacher=int(sum(x.numel() for x in learned.teacher.state_dict().values()))
        if learned.teacher is not None
        else 0,
        inference=int(sum(x.numel() for x in learned.model.state_dict().values())),
        original=int(sum(x.numel() for x in org.state_dict().values())),
    )


def example(model, sample):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.eval()(sample.data)[:2]
    assert all(torch.isfinite(x).all() for x in outputs)
    return [x.cpu() for x in outputs]


def main(kind, pin):
    assert kind in p.METHODS
    t, bound = p.start(
        kind,
        z.R / "update.py",
        z.R / "streams.py",
        z.path("preflight"),
        *p.primary(),
        gpu=True,
    )
    assert not u.filename(kind).exists()
    pre = z.read("preflight", pin)
    assert pre["discarded"]
    start = s.energy()
    dataset = u.Data(pre["streams"])
    torch.manual_seed(z.SEED)
    run = u.Session(kind, pre["compact"])
    assert run.start == pre["initial"]
    passes = list(u.schedule(dataset.lengths, pre["budget"]))
    assert list(map(len, passes)) == pre["steps"]
    copies = totals(run.model.prior, run)
    total = sum(map(len, passes))
    steps = 0
    schedule = hashlib.sha256()
    probes = []
    epochs = []
    logs = []
    when = perf_counter()
    for epoch, groups in enumerate(passes):
        viewed = bool(epoch % 2)
        buf = []
        examples = sites = 0
        for idx, group in enumerate(groups):
            schedule.update(np.asarray([epoch, len(group), *group], "<i4").tobytes())
            info = dataset.group(group, viewed, "cuda")
            steps += 1
            examples += len(group)
            sites += int(dataset.lengths[group, int(viewed)].sum())
            stats, hidden = run.step(info, steps, total)
            buf.append(stats)
            if idx == 0 or idx + 1 == len(groups) or idx % 400 == 0:
                probes.append(
                    [
                        steps,
                        c.digest(hidden.cpu().numpy().tobytes()),
                        c.digest(info.data.page.cpu().numpy().tobytes()),
                    ]
                )
            if len(buf) >= 125 or steps == 1 or idx + 1 == len(groups):
                logs.append(detail(run, kind, epoch, steps, when, buf))
        assert examples == len(dataset.units)
        epochs.append(
            dict(epoch=epoch, photograph=viewed, sites=sites, questions=examples)
        )
    assert steps == total and len(epochs) == u.EPOCHS
    selection = [dataset.group([0], f, "cuda") for f in (False, True)]
    expected = [example(run.model, x) for x in selection]
    final = u.digest(run.model)
    assert final != run.start
    state = {
        k: v0.detach().cpu().contiguous() for k, v0 in run.model.state_dict().items()
    }
    for x in state.values():
        if not torch.isfinite(x).all():
            raise ArithmeticError("Nonfinite reader")
    h = c.install(u.filename(kind), lambda f: f.write(save(state)))
    fresh = u.restored(dict(stage=kind, state=h, final=final))
    for query, values in zip(selection, expected, strict=True):
        replay = example(fresh, query)
        assert all(torch.equal(x, y) for x, y in zip(replay, values, strict=True))
    print("restored", kind, h, flush=True)
    z.publish(
        kind,
        t,
        bound,
        preflight=pin,
        streams=pre["streams"],
        seed=z.SEED,
        initial=run.start,
        final=final,
        state=h,
        bytes=u.filename(kind).stat().st_size,
        totals=copies,
        steps=steps,
        groups=schedule.hexdigest(),
        probes=probes,
        epochs=epochs,
        mask_final=c.digest(run.masker.get_state().cpu().numpy().tobytes()),
        logs=logs,
        measure=s.measure(start),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
