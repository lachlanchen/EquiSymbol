"""One optimizer, one state, four original courses with intact supervision."""

from time import perf_counter
from hashlib import sha256
import sys
import numpy as np
import torch
from safetensors.torch import load_file, save
from equisymbol.answer_runs.tape import rotary
from equisymbol.phrase_ink import restore
from research.answer_runs import course as a
from research.phrase_ink import course as t, learn
from research.written_numbers import course as d, preflight as prior
from . import interleave, study as s
from .study import c


PINS = {
    a.s.NAME: "1c3dffe29693ea921d0c67e1d2139958d38090d8c132fadee83f84c05592b5e1",
    t.s.NAME: "a8581bb1434586e80b9aac5ed4c0e82ca187682aeca82d46860a70957e3b029c",
    d.s.NAME: "963b452752d6dcd3de722c6195744b7c66391d2748327e90f7630338506cbd9c",
}
TASKS = ("read", "translate", "number", "work")
WEIGHTS = "common.safetensors"
LOG = "log.jsonl.gz"
CODE = [
    s.R / "training.py",
    s.R / "interleave.py",
    "tests/test_shared_courses.py",
    *learn.BINDINGS,
    *prior.CODE,
    a.s.R / "course.py",
    t.s.R / "course.py",
    "equisymbol/phrase_ink/restore.py",
]


def cohorts():
    checks = [owner.read("preflight", PINS[owner.NAME]) for owner in (a.s, t.s, d.s)]
    assert all(
        doc["params"] == checks[0]["params"] and doc["base"] == restore.WEIGHTS
        for doc in checks
    )
    assert checks[0]["bank"] == checks[1]["bank"]
    bodies = []
    data = {}
    for k, prep, doc in zip(TASKS[:2], (a, t), checks[:2], strict=True):
        original = prep.s.read("course", doc["course"])
        ix, raw, abc = prep.open_data(original)
        order, plan = learn.batches.schedule(ix, doc["cap"])
        for f, b in ((learn.ORDER, order), (learn.BATCH, plan)):
            assert prep.s.file(doc, f).read_bytes() == b.tobytes()
        assert not np.any(ix[order, 0] % 1024 == 0)
        bodies.append(abc)
        data[k] = (ix, raw, order, plan)
    assert bodies[0].paths == bodies[1].paths and bodies[0].seeds == bodies[1].seeds
    num, order, plan = d.open_data(d.s.read("course", checks[2]["course"]))
    for k in TASKS[2:]:
        data[k] = (*num[k], order, plan)
    counts = [len(data[k][-1]) for k in TASKS]
    assert counts == [7274, 937, 1674, 1674]
    sequence = interleave.schedule(counts)
    stats = interleave.certify(counts, sequence)
    stats["sequence_sha256"] = sha256(
        np.asarray(sequence, dtype="<i4").tobytes()
    ).hexdigest()
    stats["tasks"] = list(TASKS)
    values = {}
    for k, (ix, raw, order, plan) in data.items():
        rows = ix[order]
        assert np.all(raw[rows[:, 1] + rows[:, 2] + rows[:, 3] - 1] == 0)
        values[k] = dict(
            batches=len(plan),
            examples=len(rows),
            different_rows=len(np.unique(order)),
            inputs=int(rows[:, 2].sum()),
            targets=int(rows[:, 3].sum()),
            padded=int(plan[:, 0] @ plan[:, 1]),
            limit=int((plan[:, 0] * plan[:, 1]).max()),
        )
    assert [x["examples"] for x in values.values()] == [56748, 24576, 22116, 22116]
    assert [x["targets"] for x in values.values()] == [315667, 492641, 73125, 820971]
    return bodies[0], data, sequence, dict(schedule=stats, course=values), checks[2]


def fit(net, data, sequence):
    net.train()
    opt = learn.optimizer(net)
    batches = {
        k: list(learn.batches.values(ix, order, plan))
        for k, (ix, raw, order, plan) in data.items()
    }
    info = []
    history = []
    start = perf_counter()
    for index, (i, j) in enumerate(sequence):
        task = TASKS[i]
        batch = batches[task][j]
        rate = learn.RATE * learn.batches.times(index, len(sequence))
        state = learn.run(net, data[task][1], batch, opt, rate)
        info.append(
            dict(
                index=index + 1,
                task=task,
                local_index=j + 1,
                rate=rate,
                batch=data[task][-1][j].tolist(),
            )
        )
        history.append(state)
        if (index + 1) % 128 == 0 or index + 1 == len(sequence):
            print(
                index + 1,
                len(sequence),
                round(learn.summary(history[-128:])["mean_nats"], 5),
                round(perf_counter() - start, 3),
                flush=True,
            )
    net.eval()
    summary = learn.summary(history)
    summary["seconds"] = perf_counter() - start
    per_task = {
        k: learn.summary(
            [v for v, meta in zip(history, info, strict=True) if meta["task"] == k]
        )
        for k in TASKS
    }
    for meta, (loss, norm, right, count) in zip(
        info, torch.stack(history).cpu().tolist(), strict=True
    ):
        meta.update(mean_nats=loss, norm=norm, correct=int(right), targets=int(count))
    return info, summary, per_task


def main(stage, pin=None):
    assert (stage, pin is not None) in [("preflight", False), ("fit", True)]
    files = [
        c.check(owner.path("preflight"), PINS[owner.NAME]) for owner in (a.s, t.s, d.s)
    ]
    if pin:
        files.append(c.check(s.path("preflight"), pin))
    clock, b = s.begin(stage, *CODE, *files, gpu=True)
    abc, data, sequence, report, reference = cohorts()
    start = perf_counter()
    meter = a.s.earlier.energy.energy()
    net = rotary(restore.restore(abc, seed=d.s.SEED))
    load = perf_counter() - start
    initial = learn.signature(net)
    body = prior.frozen(net)
    assert (
        initial == reference["initial"]
        and body == reference["body"]
        and net.count() == reference["params"]
    )
    common = dict(
        courses=PINS,
        exposure=report,
        initial=initial,
        body=body,
        params=net.count(),
        base=restore.WEIGHTS,
        seed=d.s.SEED,
        rate=learn.RATE,
        torch=str(torch.__version__),
    )
    print("loaded", stage, initial, len(sequence), round(load, 2), flush=True)
    if not pin:
        reset = net.delta_state()
        probes = {}
        for task, values in data.items():
            probes[task] = prior.peak(net.train(), *values)
            assert initial != learn.signature(net)
            net.load_delta(reset)
            assert initial == learn.signature(net)
            print(task, len(probes[task]), flush=True)
        assert prior.frozen(net) == body
        s.finish(stage, clock, b, board=meter, load=load, probes=probes, **common)
        return
    pre = s.read("preflight", pin)
    assert all(pre[k] == v for k, v in common.items())
    log, stats, per_task = fit(net, data, sequence)
    assert prior.frozen(net) == body and stats["steps"] == len(sequence)
    assert all(
        x["targets"] == report["course"][k]["targets"]
        and x["steps"] == report["course"][k]["batches"]
        for k, x in per_task.items()
    )
    terminal = learn.signature(net)
    assert terminal != initial
    files = {
        WEIGHTS: c.install(s.W / WEIGHTS, lambda f: f.write(save(net.delta_state()))),
        LOG: c.rows(s.W / LOG, log),
    }
    fresh = load_file(str(c.check(s.W / WEIGHTS, files[WEIGHTS])))
    original = net.delta_state()
    assert fresh.keys() == original.keys() and all(
        torch.equal(v, original[k]) for k, v in fresh.items()
    )
    print(terminal, stats, flush=True)
    s.finish(
        stage,
        clock,
        b,
        board=meter,
        preflight=pin,
        load=load,
        files=files,
        terminal=terminal,
        train=stats,
        by_task=per_task,
        **common,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
