"""Make the five pictured WMT21 answer sets and the three complete retests.

Reuse the published cameras, orientation, action budgets, file schema and
greedy readers. No evaluation targets or scorer enter the inference loop.
"""

from __future__ import annotations

from time import perf_counter
import sys

import torch

from research.tied_writing import capture as original
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows
from . import train, news

e, data = train.e, train.c
src, past, external, free = (
    original.src,
    original.past,
    original.external,
    original.free,
)
OLD = ("shared", "tied")
NEW = train.aux.MODES
ARMS = (*OLD, *NEW)
TASK = "wmt21"
PUBLIC = data.HERE / "outputs"
FREEZE = PUBLIC / "freeze.json"


def tasks(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return (TASK, *original.tasks("tied")) if arm in NEW else (TASK,)


def keys(arm):
    for task in tasks(arm):
        for name in (
            [task]
            if task in (TASK, original.NEWS, original.REPEAT, original.CROPS)
            else past.suites(task)
        ):
            yield task, name


def destination(arm):
    tasks(arm)
    return PUBLIC / (arm + ".json")


def binding(pins):
    fits = dict(zip(NEW, pins, strict=True))
    trial_hash = read(train.release(NEW[0]))["trial"]
    trial = train.approved(trial_hash)
    modes = {a: train.validated(a, h, trial=trial) for a, h in fits.items()}
    meta = trial["meta"]
    earlier = read(e.BASE_DECISION)
    before, history = original.closed(earlier["freeze"])
    assert earlier["fit"] == meta["fit"] == before["tied"]
    assert before["news"] == news.PREVIOUS
    panel = read(data.OUT)["bindings"]["panel"]
    assert news.verify(panel)["qualified"]
    models = {a: v["weights"] for a, v in modes.items()}
    versions = dict(fits)
    for arm in OLD:
        versions[arm], models[arm] = original.route(arm, before)
        assert history[arm]["model"] == models[arm]
    assert models["shared"] == meta["teacher"] and models["tied"] == meta["weights"]
    assert len(set(models.values())) == len(ARMS)
    return dict(
        fits=fits,
        trial=trial_hash,
        versions=versions,
        models=models,
        old=before,
        previous=meta["decision"],
        earlier=earlier["freeze"],
        news=panel,
        code=sha(__file__),
    )


def groups(task, b):
    if task == TASK:
        return {task: news.inputs(b["news"])}
    return original.groups(task, b["old"])


def restore(arm, b, device):
    if arm in OLD:
        return original.restore(arm, b["old"], device)
    system = original.interface.TiedWriting.load(
        train.weight(arm),
        b["models"][arm],
        original.ASSET,
        b["old"]["optics"],
        free.original.fit.paths("joint")[1],
        device=device,
    )
    system.writer.writer.spec = dict(
        replay=read(src.PUBLIC.parent / "fit.json")["replay"]
    )
    return system, system.inventory()


def record(task, arm, model, b):
    if task != TASK:
        return original.record(task, arm, model, b["old"])
    requests = groups(task, b)[task]
    ink = model if arm == "shared" else model.writer
    answers = external.pictures(requests, ink)
    digest = save_rows(original.raw(task, arm, task), answers)
    return {task: dict(file=digest, n=len(requests))}


def emit(arm, *pins):
    start = perf_counter()
    src.bounds(16, True)
    b = binding(pins)
    dest = destination(arm)
    if (
        FREEZE.exists()
        or dest.exists()
        or any(original.raw(t, arm, k).exists() for t, k in keys(arm))
    ):
        raise FileExistsError("Retain the first complete or partial release")
    free.original.numerical()
    with original.old.job(0.72) as owner, torch.inference_mode():
        assert owner.world == 1
        a = original.old.energy(owner.gpus)
        model, params = restore(arm, b, owner.device)
        torch.cuda.synchronize()
        ready = perf_counter() - start
        body = {}
        for task in tasks(arm):
            before = original.old.energy(owner.gpus)
            t = perf_counter()
            outputs = record(task, arm, model, b)
            torch.cuda.synchronize()
            seconds = perf_counter() - t
            after = original.old.energy(owner.gpus)
            body[task] = dict(
                outputs=outputs,
                seconds=seconds,
                energy=[before, after],
                joules=original.base.joules(before, after),
            )
            print(
                "closed",
                arm,
                task,
                sum(v["n"] for v in outputs.values()),
                round(seconds, 2),
                flush=True,
            )
            original.limits(original.old.resources(start))
        z = original.old.energy(owner.gpus)
        assert b == binding(pins)
        cost = original.old.resources(start)
        original.limits(cost)
        write(
            dest,
            dict(
                arm=arm,
                binding=b,
                model=b["models"][arm],
                release=b["versions"][arm],
                tasks=body,
                inventory=params,
                load=ready,
                energy=[a, z],
                joules=original.base.joules(a, z),
                cost=cost,
            ),
        )
        print("terminal", sha(dest), flush=True)


def authenticated(b, pins):
    if tuple(pins) != ARMS:
        raise ValueError("Require both prior writers and all continuations")
    cards = {}
    for a, h in pins.items():
        f = destination(a)
        if not __debug__ or not h or sha(f) != h:
            raise ValueError("Authenticate " + a)
        x = read(f)
        assert x["arm"] == a and x["binding"] == b
        assert x["release"] == b["versions"][a] and x["model"] == b["models"][a]
        assert tuple(x["tasks"]) == tasks(a)
        original.limits(x["cost"])
        if a != "shared":
            v = x["inventory"]
            assert v["locked"] and v["total"] == original.interface.TOTAL
            assert v["writer_weights"] == x["model"]
            assert v["camera_file"] == b["old"]["camera"]
        present = set()
        for task, r in x["tasks"].items():
            for name, file in r["outputs"].items():
                assert file["n"] > 0 and file["file"] == sha(
                    original.raw(task, a, name)
                )
                present.add((task, name))
        assert present == set(keys(a))
        cards[a] = x
    return cards


def coverage(b, cards):
    ordered = [q["id"] for q in groups(TASK, b)[TASK]]
    assert len(set(ordered)) == len(ordered) == news.verify(b["news"])["count"]
    count = 0
    earlier = {}
    for k, v in cards.items():
        assert [a["id"] for a in original.answers(v, TASK)] == ordered
        assert v["tasks"][TASK]["outputs"][TASK]["n"] == len(ordered)
        count += len(ordered)
        if k in NEW:
            earlier[k] = dict(
                v, tasks={q: o for q, o in v["tasks"].items() if q != TASK}
            )
    assert len(earlier) == len(NEW)
    return count + original.coverage(earlier, b["old"])


def seal(*args):
    clock = perf_counter()
    owner = src.bounds(8, False)
    if FREEZE.exists():
        raise FileExistsError("Preserve original closure")
    b = binding(args[: len(NEW)])
    pins = dict(zip(ARMS, args[len(NEW) :], strict=True))
    cards = authenticated(b, pins)
    count = coverage(b, cards)
    cost = src.receipt(owner, clock)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(FREEZE, dict(binding=b, pins=pins, count=count, cost=cost))
    print("terminal", sha(FREEZE), count, flush=True)


def closed(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Authenticate the complete release")
    doc = read(FREEZE)
    b = doc["binding"]
    assert b == binding([b["fits"][a] for a in NEW])
    return b, authenticated(b, doc["pins"])


if __name__ == "__main__":
    task, *args = sys.argv[1:]
    if task == "seal":
        seal(*args)
    else:
        emit(task, *args)
