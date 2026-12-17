"""Controlled full-block tuning on real question pairs, with visual book rehearsal."""

from __future__ import annotations
from statistics import median
from time import perf_counter
from hashlib import sha256
import gc
import os
import sys
import torch
from safetensors.torch import save_file

from research.train_stream_corpus import energy
from research.glyph_context import train as shared
from research.stream_runtime import job
from research.stream_legend import read, sha, write
from research import train_stream_glance as io
from research.answer_prediction.train import guard
from research.glyph_law.inputs import bounds
from research.reading_transfer import geometry, batches, learning as base
from research.question_change import paths as origin
from equisymbol import grouped_reading
from . import learning, teacher, reserve

PUBLIC = reserve.PUBLIC
PRIVATE = reserve.PRIVATE
TRIAL = PUBLIC / "trial.json"
PARENT = "c10c4639ba5bd2f03910b8a90ada2e2f0c7f6e8955cee298536d3d149923f332"
SOURCE = "72652e6d8de5b8fbd67ed0a5b79ef12aa9a4bf16424b876f181ecc4d67945cf5"
ORDER = 32768
FILES = sorted(
    set(
        [
            *shared.FILES,
            *geometry.CODE,
            "equisymbol/grouped_reading.py",
            "research/reading_transfer/learning.py",
            "research/reading_transfer/interaction.py",
            "research/reading_transfer/batches.py",
            "research/question_change/student.py",
            "research/context_words/train.py",
            "research/context_words/learning.py",
        ]
    )
)


def paths(mode):
    if mode not in learning.MODES:
        raise ValueError(mode)
    return PUBLIC / (mode + ".json"), PRIVATE / mode


def bindings(targets, study):
    if study != reserve.DESIGN or sha(PUBLIC / "protocol.md") != study:
        raise ValueError("Need original training rule")
    labels = origin.read(teacher.DEST, targets)
    b = labels["bindings"]
    assert teacher.bindings(b["roster"], b["signals"]) == b
    parent = origin.read(shared.paths("shared")[0], PARENT)
    assert sha(shared.TRIAL) == SOURCE and parent["job"]["trial"] == SOURCE
    plan = geometry.verify(origin.PLAN)
    assert plan["updates"] == 10477
    return dict(
        study=study,
        targets=targets,
        signals=b["signals"],
        requests=b["roster"],
        geometry=origin.PLAN,
        parent=PARENT,
        source=SOURCE,
        initial=parent["final"],
        weights=parent["weights"],
        books=io.plan.SOURCE,
        shuffle=shared.ORDERS[ORDER],
        visits=learning.VISITS,
        code={p: sha(p) for p in FILES},
    )


def immutable(net):
    h = sha256()
    for k, t in sorted(net.state_dict().items()):
        if learning.stage(k) is None:
            h.update(k.encode())
            h.update(str(tuple(t.size())).encode())
            h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Data:
    def __init__(self, b, device):
        course, bank = base.prepare(read(geometry.OUT), device)
        assert len(course.rows) == origin.COUNT and len(course.matches) == origin.PAIRS
        course.plans = course.plans + tuple(
            batches.plan(course.rows, course.matches, i) for i in range(2, learning.VISITS)
        )
        if not all(len(plan) == course.length for plan in course.plans):
            raise ArithmeticError("Epoch lengths differ")
        book = shared.Windows(io.plan.data.authenticated(b["books"]), ORDER, device)
        self.total = learning.VISITS * course.length
        groups = shared.draw.GROUPS
        cases = (self.total // learning.practice.EVERY) * learning.practice.PRACTICE
        used = book.keys.reshape(-1)[:cases]
        assert len(used) == cases
        kind = shared.draw.unpack(used)[:, 0].astype(int)
        assert kind.min() >= 0 and kind.max() < len(groups)
        self.order = dict(
            scheduled=[batches.digest(plan) for plan in course.plans],
            corpus={name: int((kind == i).sum()) for i, name in enumerate(groups)},
            books=sha256(used.tobytes()).hexdigest(),
            windows=len(used),
            positions=int(len(used) * shared.images.WINDOW),
        )
        assert self.order["scheduled"][:2] == read(geometry.OUT)["schedules"]
        self.device = device
        self.course = course
        self.bank = bank
        self.book = book
        self.shared = shared.restore("shared", b["parent"], b["source"], device).layer
        assert io.signature(self.shared) == b["initial"]
        self.mentor = learning.book_reader(self.shared)
        self.pin = b["targets"]

    def setup(self, arm):
        guidance = learning.Feedback(self.course, self.pin, arm)
        system = learning.Training(self.shared, arm)
        opt = system.optimizer()
        group = {g["name"]: sum(p.numel() for p in g["params"]) for g in opt.param_groups}
        assert group.get("auxiliary", 0) == 32768 * (arm != "direct")
        net = system.net
        assert net.size() == learning.PARAMETERS - learning.FREED
        spec = dict(
            active=group["body"] + group["selection"],
            counts=group,
            stored=net.size(),
            inventory=net.inventory(),
            initial=io.signature(net),
            stationary=immutable(net),
            training=io.signature(system),
            roster=self.order,
            targets=guidance.summary,
            target_bytes=guidance.bytes,
        )
        return system, opt, guidance, spec

    def step(self, system, opt, marks, i, *, source=None, rehearse=False):
        k = i if source is None else source
        m = i + 1
        every = learning.practice.EVERY
        group = (
            self.book.task(m if m % every == 0 else every, False) if m % every == 0 or rehearse else None
        )
        return learning.update(
            system, opt, self.bank, self.course[k], marks[k], m, self.total, group, self.mentor
        )


def probe(dataset, mode, started):
    system, opt, marks, spec = dataset.setup(mode)
    t = perf_counter()
    ids = range(dataset.course.length)
    plan = dataset.course.plans[0]
    heavy = [
        max(ids, key=lambda i: len(plan[i].rows) * plan[i].width),
        max(ids, key=lambda i: plan[i].pairs * plan[i].width),
    ]
    records = []
    for i, j in enumerate(heavy):
        records.append(dataset.step(system, opt, marks, i, source=j, rehearse=True))
    for i in range(8):
        records.append(dataset.step(system, opt, marks, i))
    torch.cuda.synchronize()
    clocks = []
    for i in range(8, 136):
        begin = perf_counter()
        records.append(dataset.step(system, opt, marks, i))
        torch.cuda.synchronize()
        clocks.append(perf_counter() - begin)
    result = learning.summarize(torch.stack(records).sum(0), len(records))
    original = dict(dataset.shared.named_parameters())
    checked = {}
    for j in range(4):
        name = "encoder.layers." + str(j) + ".qkv.weight"
        p = dict(system.net.named_parameters())[name]
        checked[str(j)] = float((p.detach() - original[name]).abs().max())
    assert min(checked.values()) > 0 and immutable(system.net) == spec["stationary"]
    assert result["book_hidden"] > 0 and result["book_visible"] > 0
    assert (result["predictor_norm"] > 0) == (mode != "direct")
    duration = max(median(clocks), sum(clocks) / len(clocks))
    summary = dict(
        steps=len(records),
        long=heavy,
        elapsed=perf_counter() - t,
        timing=clocks,
        planned_seconds=duration * dataset.total,
        updates=checked,
        fields=result,
        cost=guard(started),
    )
    del system, opt, marks
    return spec, summary


def trial(targets, study):
    t = perf_counter()
    bounds(20, True)
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    b = bindings(targets, study)
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        ds = Data(b, run.device)
        measures, stats = {}, {}
        for arm in learning.MODES:
            print("trial", arm, flush=True)
            measures[arm], stats[arm] = probe(ds, arm, t)
            gc.collect()
            torch.cuda.empty_cache()
            assert io.signature(ds.shared) == b["initial"]
            print("estimate", arm, stats[arm]["planned_seconds"], flush=True)
        assert len({a["initial"] for a in measures.values()}) == 1
        assert measures["next"]["training"] == measures["aligned"]["training"]
        approved = all(s["planned_seconds"] < 6000 for s in stats.values())
        assert b == bindings(targets, study)
        cost = guard(t)
        assert cost["wall_seconds"] < 1800
        write(
            TRIAL,
            dict(
                bindings=b,
                measure=measures,
                timing=stats,
                admitted=approved,
                seed=batches.SEED,
                traversals=learning.VISITS,
                total=ds.total,
                reset=True,
                cost=cost,
                board=[start, energy(run.gpus)],
            ),
        )
        print("trial", approved, sha(TRIAL), flush=True)


def fit(arm, pin, cursor=None):
    t = perf_counter()
    bounds(20, True)
    out, folder = paths(arm)
    if out.exists() or folder.exists() != bool(cursor):
        raise FileExistsError("Keep earlier outputs")
    trial = origin.read(TRIAL, pin)
    b = trial["bindings"]
    assert trial["admitted"] and trial["reset"] and b == bindings(b["targets"], b["study"])
    total = trial["total"]
    with job(0.78) as run:
        assert run.world == 1
        start = energy(run.gpus)
        ds = Data(b, run.device)
        system, opt, marks, spec = ds.setup(arm)
        net = system.net
        assert total == ds.total and spec == trial["measure"][arm]
        meta = dict(
            arm=arm, trial=pin, schedule=total, torch=str(torch.__version__), seed=batches.SEED, **spec
        )
        if cursor:
            if sha(folder / "cursor.json") != cursor:
                raise ValueError("Need authentic restart")
            state = io.resume(folder, system, opt, meta)
        else:
            folder.mkdir(parents=True)
            state = dict(job=meta, step=0, runs=[], history=[])
        event = dict(
            invocation=os.environ["INVOCATION_ID"], start=state["step"], cursor=cursor, before=start
        )
        state["runs"].append(event)
        last = perf_counter()
        accumulator = 0
        for i in range(state["step"], total):
            step = i + 1
            accumulator = accumulator + ds.step(system, opt, marks, i)
            if step % 128 and step % ds.course.length:
                continue
            stats = learning.summarize(accumulator, step - state["step"])
            cost = guard(t)
            event["cost"] = cost
            assert sum(z["cost"]["wall_seconds"] for z in state["runs"]) < 7200
            now = perf_counter()
            record = dict(first=state["step"] + 1, last=step, seconds=now - last, **stats)
            state["history"].append(record)
            state["step"] = step
            print(
                "learn",
                arm,
                step,
                total,
                round(stats["nll"], 4),
                round(stats["cosine"], 4),
                round(stats["located"] / stats["questions"], 4),
                round(now - t, 2),
                cost["allocated"],
                flush=True,
            )
            if step % 1024 == 0 or step % ds.course.length == 0:
                io.save(folder, system, opt, state)
                print("cursor", step, sha(folder / "cursor.json"), flush=True)
            last = perf_counter()
            accumulator = 0
        trace = state["history"]
        assert state["step"] == trace[-1]["last"] == total and trace[0]["first"] == 1
        assert all(a["last"] + 1 == d["first"] for a, d in zip(trace, trace[1:]))

        def count(key):
            return sum(r[key] for r in trace)

        assert count("questions") == learning.VISITS * origin.COUNT
        assert count("pairs") == learning.VISITS * origin.PAIRS
        supervised = int(arm != "direct")
        assert count("pieces") == supervised * marks.summary["pieces"]
        assert count("covered") == supervised * marks.summary["marks"]
        assert count("predicted_rows") == supervised * learning.VISITS * marks.summary["supported"]
        assert immutable(net) == spec["stationary"]
        assert io.signature(ds.shared) == b["initial"]
        assert count("book_hidden") > 0 and count("book_visible") > 0
        final = io.signature(net)
        assert final != spec["initial"]
        curve = folder / "history.json"
        file = folder / "weights.safetensors"
        write(curve, trace)
        save_file(io.weights(net), str(file))
        digest = sha(file)
        clone = grouped_reading.restore(file, digest, "deletion", run.device).layer
        assert io.signature(clone) == final and immutable(clone) == spec["stationary"]
        event["after"] = energy(run.gpus)
        event["cost"] = guard(t)
        assert sum(z["cost"]["wall_seconds"] for z in state["runs"]) < 7200
        counts = {
            k: count(k)
            for k in (
                "questions",
                "pairs",
                "transfers",
                "located",
                "both",
                "predicted_rows",
                "pieces",
                "covered",
                "book_hidden",
                "book_hidden_exact",
                "book_visible",
                "book_visible_exact",
            )
        }
        write(
            out,
            dict(
                job=meta,
                runs=state["runs"],
                step=total,
                final=final,
                origin=b["weights"],
                history=sha(curve),
                weights=digest,
                trained=io.signature(system),
                bytes=file.stat().st_size,
                counts=counts,
                cursor=sha(folder / "cursor.json"),
                last=trace[-1],
            ),
        )
        print("fit", digest, sha(out), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise ValueError("Use trial TARGETS PROGRAM or MODE TRIAL [CURSOR]")
    if sys.argv[1] == "trial":
        trial(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
