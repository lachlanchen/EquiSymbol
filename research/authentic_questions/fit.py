"""A fixed single rehearsal pass on the original, independently reloadable model."""

from time import perf_counter
import sys
import gc
import torch
import numpy as np
from safetensors.torch import load_file, save
from research.answer_runs import preflight, course
from research.phrase_ink import learn
from equisymbol.phrase_ink import restore
from equisymbol.answer_runs.tape import rotary
from equisymbol.answer_runs import release
from . import study as s, enroll
from .study import c, previous

PEAK = 2e-5
CODE = [*enroll.CODE, s.R / "fit.py"]


def init(abc):
    first = previous.read("fit", s.RESTORE)
    assert (
        first["course"] == s.COURSE and first["files"][learn.WEIGHTS] == release.READING
    )
    model = rotary(restore.restore(abc, seed=previous.SEED))
    model.load_delta(load_file(str(previous.file(first, learn.WEIGHTS)), device="cpu"))
    model.enable(True)
    assert learn.signature(model) == first["terminal"]
    assert model.count() == first["params"]
    return model


def room(net, abc, ix, data, cap):
    original = net.delta_state()
    ref = learn.signature(net)
    comparison = preflight.compare(net, abc, data, ix)
    order, plan = learn.batches.schedule(ix, cap)
    groups = list(learn.batches.values(ix, order, plan))

    def state(batch):
        return learn.summary([learn.run(net, data, batch)])

    net.eval()
    before = state(groups[0])
    indices = [
        0,
        max(range(len(groups)), key=lambda j: plan[j, 0] * plan[j, 1]),
        max(range(len(groups)), key=lambda j: groups[j][0][:, 3].sum()),
    ]
    probe = []
    opt = learn.optimizer(net)
    net.train()
    for j in indices:
        result = learn.summary([learn.run(net, data, groups[j], opt, PEAK)])
        assert result["largest_gradient"] > 0
        probe.append(dict(index=j, **result))
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in net.parameters()
        if p.requires_grad
    )
    assert learn.signature(net) != ref
    net.zero_grad(set_to_none=True)
    net.load_delta(original)
    assert learn.signature(net) == ref
    net.eval()
    after = state(groups[0])
    assert before == after and abs(before["mean_nats"] - probe[0]["mean_nats"]) < 1e-6
    return order, plan, dict(cache=comparison, updates=probe, first=before, reset=after)


def train(net, ix, data, order, plan, check):
    net.train()
    opt = learn.optimizer(net)
    log = []
    start = perf_counter()
    for i, group in enumerate(learn.batches.values(ix, order, plan)):
        score = learn.run(
            net, data, group, opt, PEAK * learn.batches.times(i, len(plan))
        )
        if i == 0:
            assert abs(float(score[0]) - check["first"]["mean_nats"]) < 1e-6
        log.append(score)
        if (i + 1) % 128 == 0 or i + 1 == len(plan):
            print(
                i + 1,
                len(plan),
                round(learn.summary(log[-128:])["mean_nats"], 4),
                round(perf_counter() - start, 1),
                flush=True,
            )
    net.eval()
    result = learn.summary(log)
    result["seconds"] = perf_counter() - start

    def trajectory():
        for j, e in enumerate(learn.records(torch.stack(log).cpu().tolist(), plan)):
            yield dict(e, rate=PEAK * learn.batches.times(j, len(plan)))

    return result, list(trajectory())


def main(pin, parent):
    assert parent == s.RESTORE
    t, b = s.begin(
        "fit",
        *CODE,
        c.check(s.path("course"), pin),
        c.check(previous.path("fit"), parent),
        gpu=True,
    )
    doc = s.read("course", pin)
    ix, data = enroll.restore(doc)
    assert doc["panel"]["qualified"] and doc["cap"] == course.CAP == 2048
    board = previous.earlier.energy.energy()
    start = perf_counter()
    abc = course.tapes().abc
    net = init(abc)
    elapsed = perf_counter() - start
    initial = learn.signature(net)
    params = net.count()
    assert params["adapted"] == 1474560
    print("restore", round(elapsed, 2), initial, flush=True)
    order, plan, check = room(net, abc, ix, data, doc["cap"])
    assert learn.signature(net) == initial
    assert len(plan) == doc["steps"] and len(order) == doc["train"]["lines"]
    assert np.all(ix[order, 0] % 1024 != 0)
    assert set(order.tolist()) == set(np.nonzero(ix[:, 0] % 1024)[0].tolist())
    print("reset", len(order), len(plan), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    before = learn.replay(net, ix, data, doc["cap"])
    first = previous.read("fit", parent)["calibration"]["adapted"]
    assert before["targets"] == first["targets"]
    print("calibration", before, flush=True)
    stats, history = train(net, ix, data, order, plan, check)
    after = learn.replay(net, ix, data, doc["cap"])
    terminal = learn.signature(net)
    assert terminal != initial and stats["targets"] == doc["train"]["answers"]
    assert after["targets"] == before["targets"] == doc["calibration"]["answers"]
    files = {}
    for k, m in ((learn.ORDER, order), (learn.BATCH, plan)):
        files[k] = c.install(s.W / k, lambda f: f.write(m.astype("<i4").tobytes()))
    files[learn.WEIGHTS] = c.install(
        s.W / learn.WEIGHTS, lambda f: f.write(save(net.delta_state()))
    )
    files[learn.LOG] = c.rows(s.W / learn.LOG, history)
    print("finished", stats, after, terminal, flush=True)
    s.finish(
        "fit",
        t,
        b,
        board=board,
        course=pin,
        previous=parent,
        cap=doc["cap"],
        initial=initial,
        terminal=terminal,
        load_s=elapsed,
        params=params,
        files=files,
        peak=PEAK,
        reset=check,
        train=stats,
        calibration=dict(previous=first, before=before, after=after),
        torch=torch.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
