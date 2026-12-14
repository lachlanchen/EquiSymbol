"""One locked device, one training stage, and a terminal-only release."""

from __future__ import annotations
from hashlib import sha256
import os
import gc
import sys
from time import perf_counter
from statistics import mean

from safetensors.torch import load_file, save_file
import torch

from research import compile_stream_thumbnails as plan
from research import stream_glance_lesson as lesson
from research import stream_visual_pretraining as pages
from research import stream_page_schedule as order
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import read, sha, write
from radial.stream_selection_base import lexicon
from radial.stream_visual_encoder import Painter
from radial.stream_visual_quotation import restore
from radial.stream_glance import ARMS, PRETRAIN

REG = plan.PUBLIC / "jobs.json"
ADMISSION = plan.PUBLIC / "preflight.json"
METHOD = plan.PUBLIC / "optimization.md"
STUDY = "29b8e1b65ceee55391acee41db2d0ad6a6a6424690d9cc9e4dbb0b18347d9174"
SCHEDULE = "e77522a8ea2f7dc2681159911c4c4021a54e6a65623503cecd16d2fdad5dbf2b"
NQUESTIONS = 13575
EPOCHS = 5
PROBE = 48
REPORT = 128
SAVE = 1024
CODE = [
    "research/train_stream_glance.py",
    "research/stream_glance_lesson.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
    "radial/stream_scalar.py",
    "radial/stream_selection_base.py",
]


def manifest():
    if not __debug__ or sha(METHOD) != STUDY:
        raise ValueError("Changed methods")
    fixed = plan.verify(SCHEDULE, bind=False)
    assert (
        fixed["preparation"]["steps"] == plan.STEPS
        and fixed["questions"]["total"]["updates"] == NQUESTIONS
    )
    assert fixed["bindings"]["scripts"] == {p: sha(p) for p in plan.SCRIPT}
    return dict(
        format="glance/1",
        training=SCHEDULE,
        method=STUDY,
        steps=dict(paint=plan.STEPS, find=NQUESTIONS),
        code={p: sha(p) for p in CODE},
        dimensions=fixed["dimensions"],
        seeds=[lesson.BODY_SEED, lesson.SHARED_SEED, lesson.QUESTION_SEED, lesson.DROPOUT_SEED],
        hardware=dict(cards=1, host_cores=2, host_GiB=17, device_GiB=19, seconds=7200, swap=0),
    )


def registration(pin):
    if not __debug__ or pin != SCHEDULE or REG.exists():
        raise ValueError("Need fresh job ledger")
    write(REG, manifest())
    print(sha(REG), flush=True)


def authorize(pin):
    if not __debug__ or not pin or sha(REG) != pin or read(REG) != manifest():
        raise ValueError("Job changed after registration")
    return plan.verify(SCHEDULE)


def paths(stage, arm):
    if stage not in ("find", "paint") or arm not in (ARMS if stage == "find" else PRETRAIN):
        raise ValueError("Unknown training stage")
    return plan.PUBLIC / f"{stage}-{arm}.json", plan.PRIVATE / (stage + "-" + arm)


def signature(net):
    return sha256(
        b"".join(
            k.encode() + str(tuple(x.shape)).encode() + x.detach().contiguous().cpu().numpy().tobytes()
            for k, x in sorted(net.state_dict().items())
        )
    ).hexdigest()


def weights(cpu_model):
    return {k: x.detach().cpu().contiguous() for k, x in cpu_model.state_dict().items()}


def document(stage, arm, pin, registration, admission):
    target, root = paths(stage, arm)
    record = read(target)
    file = root / "weights.safetensors"
    if not (
        pin
        and sha(target) == pin
        and record["stage"] == stage
        and record["arm"] == arm
        and record["registration"] == registration
        and record["admission"] == admission
        and record["steps"] == read(REG)["steps"][stage]
        and record["file"] == str(file)
        and record["weights"] == sha(file)
        and record["progress"] == sha(root / "history.json")
    ):
        raise ValueError("Missing or changed terminal model")
    return record


def guard(start):
    result = resources(start)
    if (
        result["wall_seconds"] >= 7200
        or result["cgroup_peak"] > 17 * 2**30
        or result["allocated"] >= 19 * 2**30
        or result["swap"]
    ):
        raise RuntimeError("Job resource limit exceeded")
    return result


class Painting:
    def __init__(self, report, device):
        self.device = device
        info = plan.data.authenticated(plan.SOURCE)
        self.keys, check = order.shuffled(info, plan.STEPS)
        if check != report["preparation"]:
            raise ValueError("Window order changed")
        self.examples = pages.Pages(lexicon()[0], "fit")
        assert self.examples.source.binary == info["fit"]["binary"]
        self.views = pages.Images.load(device)
        origin = plan.prev.audit.train
        file = origin.FOLDER / read(origin.FINAL)["selected"]["file"]
        assert sha(file) == read(plan.prev.audit.RECEIPT)["weights"]
        net = Painter()
        net.load_state_dict(load_file(str(file)), strict=True)
        self.mentor = net.requires_grad_(False).eval().to(device)
        self.n = plan.STEPS

    def step(self, net, opt, i, quick=False):
        batch = order.unpack(self.keys[i - 1])

        def produce(part):
            lo = part * lesson.MICRO
            values = self.examples.pull(batch[lo : lo + lesson.MICRO])
            task = pages.fetch(self.views, values, 2 * (i - 1) + part)
            return lesson.paint(net, self.mentor, task)

        return lesson.update(net, opt, "paint", i, self.n, produce)


class Finding:
    def __init__(self, report, device):
        self.device = device
        self.cache = plan.prev.data.Cache(plan.prev.REGISTRY, device)
        self.batches = [(int(t), ids) for epoch in self.cache.epochs for t, ids in epoch]
        self.n = len(self.batches)
        self.probe = [(t, ids) for t, ids in self.batches if t == 960 and len(ids) == 32][:PROBE]
        assert self.cache.meta["schedule"] == report["questions"]
        assert len(self.probe) == PROBE and self.n == NQUESTIONS
        self.mentor = restore("pages", plan.READER, device=device)

    def step(self, net, opt, i, quick=False):
        t, ids = (self.probe if quick else self.batches)[i - 1]
        page, truth = self.cache.get(t, ids)
        return lesson.update(
            net,
            opt,
            "find",
            i,
            self.n,
            lambda _: lesson.find(net, self.mentor, page, truth, self.cache.bank),
        )


def disposable(source, arm, stage):
    initial = None
    if stage == "find":
        initial = lesson.make(arm, "paint").state_dict()
    net = lesson.make(arm, stage, initial)
    identity = signature(net)
    opt = lesson.setup(net, stage, source.device)
    elapsed = []
    sums = None
    torch.cuda.synchronize()
    for i in range(1, PROBE + 1):
        t = perf_counter()
        stats = source.step(net, opt, i, quick=True)
        torch.cuda.synchronize()
        elapsed.append(perf_counter() - t)
        sums = stats if sums is None else sums + stats
    assert signature(net) != identity
    projection = mean(elapsed[-32:]) * source.n
    detail = dict(
        arm=arm,
        stage=stage,
        initial=identity,
        steps=PROBE,
        parameters=sum(p.numel() for p in net.parameters()),
        seconds=elapsed,
        projection=projection,
        peak=torch.cuda.max_memory_allocated(),
        training=lesson.summary(stage, sums, PROBE),
    )
    print(stage, arm, projection, detail["peak"], detail["training"]["mean_loss"], flush=True)
    return detail


def preflight(owner, pin, report, start, e0):
    if ADMISSION.exists():
        raise FileExistsError(ADMISSION)
    checks = []
    for stage, arms, cls in (("paint", PRETRAIN, Painting), ("find", ["wide"], Finding)):
        dataset = cls(report, owner.device)
        for arm in arms:
            torch.cuda.reset_peak_memory_stats()
            checks.append(disposable(dataset, arm, stage))
            gc.collect()
        del dataset
        gc.collect()
        torch.cuda.empty_cache()
    assert checks[0]["initial"] == checks[1]["initial"]
    good = all(r["peak"] < 19 * 2**30 and 0 < r["projection"] < 6000 for r in checks)
    cost = guard(start)
    write(
        ADMISSION,
        dict(registration=pin, checks=checks, admitted=good, energy=[e0, energy(owner.gpus)], cost=cost),
    )
    print("preflight", sha(ADMISSION), good, cost, flush=True)


def save(root, net, opt, record):
    current = root / "cursor.json"
    old = read(current) if current.exists() else {}
    step = record["step"]
    if old and (old["step"] >= step or old["job"] != record["job"]):
        raise ValueError("Never replace a different or later checkpoint")
    target = root / f"recovery-{step}.pt"
    if target.exists():
        raise FileExistsError(target)
    work = root / "saving.part"
    torch.save(
        dict(
            net=net.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            device=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None,
            state=record,
        ),
        work,
    )
    os.replace(work, target)
    slip = dict(
        job=record["job"], step=step, file=target.name, checkpoint=sha(target), tensors=signature(net)
    )
    write(current, slip)
    if old:
        path = root / f"recovery-{old['step']}.pt"
        if old["file"] == path.name and path.is_file() and sha(path) == old["checkpoint"]:
            path.unlink()
    return slip


def resume(root, net, opt, meta):
    slip = read(root / "cursor.json")
    if (
        slip["job"] != meta
        or slip["file"] != f"recovery-{slip['step']}.pt"
        or sha(root / slip["file"]) != slip["checkpoint"]
    ):
        raise ValueError("Recovery checksum or identity differs")
    loaded = torch.load(root / slip["file"], weights_only=True, map_location="cpu")
    state = loaded["state"]
    net.load_state_dict(loaded["net"], strict=True)
    opt.load_state_dict(loaded["optimizer"])
    assert signature(net) == slip["tensors"] and state["step"] == slip["step"] and state["job"] == meta
    torch.set_rng_state(loaded["rng"])
    if loaded["device"] is not None:
        torch.cuda.set_rng_state(loaded["device"])
    return state


def fit(owner, pin, report, start, e0, stage, arm, admission, ancestor=None):
    card, root = paths(stage, arm)
    if card.exists():
        raise FileExistsError(card)
    if not admission or sha(ADMISSION) != admission:
        raise ValueError("Need independent preflight pin")
    check = read(ADMISSION)
    assert check["registration"] == pin and check["admitted"] is True
    assert all(r["projection"] < 6000 and r["peak"] < 19 * 2**30 for r in check["checks"])
    source = (Painting if stage == "paint" else Finding)(report, owner.device)
    init = None
    if stage == "find" and arm != "fresh":
        previous = document("paint", arm, ancestor, pin, admission)
        init = load_file(previous["file"])
    elif ancestor is not None:
        raise ValueError("Unexpected predecessor")
    net = lesson.make(arm, stage, init)
    initial = signature(net)
    if stage == "paint":
        assert check["checks"][PRETRAIN.index(arm)]["initial"] == initial
    else:
        assert net.dimensions() == report["dimensions"][arm]
    opt = lesson.setup(net, stage, owner.device)
    meta = dict(
        registration=pin,
        admission=admission,
        ancestor=ancestor,
        stage=stage,
        arm=arm,
        initial=initial,
        field=signature(net.field),
        parameters=sum(p.numel() for p in net.parameters()),
        module=str(torch.__version__),
        classes=net.__class__.__name__,
        total=source.n,
    )
    cursor = root / "cursor.json"
    if not root.exists():
        root.mkdir(parents=True)
        state = dict(job=meta, step=0, history=[], runs=[])
    elif cursor.exists():
        state = resume(root, net, opt, meta)
    else:
        raise FileExistsError("No verified resume point")
    run = dict(begin_step=state["step"], energy=e0, invocation=os.environ.get("INVOCATION_ID", ""))
    state["runs"].append(run)
    previous = state["step"]
    accum = None
    torch.cuda.synchronize()
    then = perf_counter()
    i = previous
    since = then
    for i in range(previous + 1, source.n + 1):
        stats = source.step(net, opt, i)
        accum = stats if accum is None else accum + stats
        if i % REPORT and i != source.n:
            continue
        metrics = lesson.summary(stage, accum, i - previous)
        now = perf_counter()
        detail = dict(
            begin=previous,
            step=i,
            peak=torch.cuda.max_memory_allocated(),
            seconds=now - since,
            **metrics,
        )
        previous = i
        state["history"].append(detail)
        state["step"] = i
        cost = guard(start)
        run.update(step=i, elapsed=now - then, cost=cost, latest_energy=energy(owner.gpus))
        print(
            arm,
            stage,
            i,
            round(metrics["mean_loss"], 5),
            round(metrics["exact"], 5),
            round(detail["seconds"], 3),
            detail["peak"],
            flush=True,
        )
        if i % SAVE == 0 or i == source.n:
            save(root, net, opt, state)
        previous = i
        write(root / "progress.json", dict(record=detail, step=i, job=meta))
        since = now
        accum = None
    assert i == state["step"] == source.n
    history = state["history"]
    assert history[0]["begin"] == 0 and history[-1]["step"] == source.n
    assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
    if stage == "find":
        assert sum(k["requests"] for k in history) == report["questions"]["total"]["presentations"]
    final = signature(net)
    slip = read(cursor)
    assert slip["step"] == i and slip["tensors"] == final != initial
    file = root / "weights.safetensors"
    if not file.exists():
        save_file(weights(net), str(file))
    restored = lesson.make(arm, stage, init)
    restored.load_state_dict(load_file(str(file)), strict=True)
    assert signature(restored) == final
    write(root / "history.json", history)
    elapsed = sum(item["seconds"] for item in history)
    v = dict(
        **meta,
        steps=i,
        updates=i,
        final=final,
        final_field=signature(restored.field),
        file=str(file),
        weights=sha(file),
        bytes=file.stat().st_size,
        progress=sha(root / "history.json"),
        recovery=sha(cursor),
        checkpoint=slip["checkpoint"],
        diagnostics=history,
        runs=state["runs"],
        training_seconds=elapsed,
        cost=guard(start),
        last_energy=energy(owner.gpus),
    )
    write(card, v)
    print("verified", stage, arm, i, sha(card), v["weights"], v["cost"], flush=True)


def run(pin, stage, *params):
    start = perf_counter()
    if stage != "probe" and stage not in ("paint", "find"):
        raise ValueError("Unknown fit type")
    with job(0.635) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        e0 = energy(owner.gpus)
        report = authorize(pin)
        if stage == "probe":
            assert not params
            preflight(owner, pin, report, start, e0)
        else:
            fit(owner, pin, report, start, e0, stage, *params)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        registration(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
