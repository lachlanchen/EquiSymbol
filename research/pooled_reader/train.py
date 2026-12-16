"""Train a single architecture for drawing, grouping and reading marks."""

from __future__ import annotations

import gc
import os
import sys
from time import perf_counter

from safetensors.torch import load_file, save_file
import torch

from equisymbol.pooled_reader import ARMS, Reader
from radial.stream_selection_base import lexicon
from radial.stream_visual_encoder import Painter
from research import stream_page_schedule as draw
from research import stream_visual_pretraining as images
from research import train_stream_glance as io
from research import train_ilm_prediction as previous
from research.answer_prediction import train as original
from research.glyph_law.inputs import bounds
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

from . import index, teacher, learning as task


PUBLIC = index.PUBLIC
PRIVATE = index.PRIVATE
TRIAL = PUBLIC / "trial.json"
PROCEDURE = "fd50e298956f1a0e0fc7e8c8d72a2f60cef0448f04fb49cfd04241f4bee27b21"
INDEX = "0a5d451e0f5123a14551e3cdb3716fa5067ec9089cd3a093b7090b9da3be2eaa"
RECOUNT = "60fc49ffed6944e8901cda718339519ed081732d2f05af367be5411c3d5b11ef"
ORDERS = {
    16384: "3e9fc5eff2cbd31cd031a780f8cc9f505caba8700d6593702fdac6132ad8a1ce",
    32768: "b2de9f46106003e484b05db788fcf8ba4468f4a48236489e593936954b7ec689",
}
PERIOD = 14830
FILES = sorted(
    set(
        [
            *original.FILES,
            *index.CODES,
            *teacher.SCRIPTS,
            "equisymbol/pooled_reader.py",
            "research/pooled_reader/train.py",
            "research/pooled_reader/learning.py",
            "research/answer_prediction/train.py",
            "research/pooled_reader/unicode_check.py",
            "radial/stream_scalar.py",
            "radial/stream_selection_base.py",
            "research/stream_page_index.py",
            "research/stream_page_index.cpp",
            "research/stream_visual_pretraining.py",
            "research/prepare_stream_pages.py",
            "research/stream_page_schedule.py",
            "research/compile_stream_thumbnails.py",
            "research/train_stream_pages.py",
        ]
    )
)


def signature(pin):
    if (
        not __debug__
        or sha(PUBLIC / "learning.md") != PROCEDURE
        or sha(index.REPORT) != INDEX
        or sha(PUBLIC / "recount.json") != RECOUNT
        or sha(teacher.REPORT) != pin
    ):
        raise ValueError("Require alignment and projection receipts")
    assert read(index.REPORT)["bindings"] == index.bindings()
    assert read(PUBLIC / "recount.json")["index"] == INDEX
    assert read(teacher.REPORT)["bindings"] == teacher.contract(INDEX)
    p = io.plan.prev.audit
    assert sha(p.RECEIPT) == io.plan.IMAGES
    fit = read(p.train.FINAL)
    visual = read(p.RECEIPT)
    assert sha(p.train.FINAL) == visual["fit"]
    assert fit["selected"]["weights"] == visual["weights"]
    assert sha(io.plan.data.SOURCE) == io.plan.SOURCE
    course = read(original.COURSE.REG)
    assert course == original.COURSE.manifest(index.SCHEDULE) and course["total"]["steps"] == PERIOD
    return dict(
        protocol=index.PROTOCOL,
        procedure=PROCEDURE,
        teacher=pin,
        index=INDEX,
        replay=RECOUNT,
        visual=io.plan.IMAGES,
        painter=visual["weights"],
        corpus=io.plan.SOURCE,
        course=index.COURSE,
        total=course["total"],
        steps=PERIOD,
        parameters=task.COUNT,
        modes=list(task.PRESET),
        peak_rates=task.RATE,
        guidance=task.TAP,
        mixed=dict(rows=task.PRACTICE, every=task.EVERY, scale=task.ALPHA),
        seed=task.SEED,
        code={f: sha(f) for f in FILES},
        torch=str(torch.__version__),
    )


def paths(arm):
    if arm not in task.PRESET:
        raise ValueError("Unknown arm")
    return PUBLIC / (arm + ".json"), PRIVATE / arm


def restore(arm, pin, trial, device="cpu"):
    record, folder = paths(arm)
    if not __debug__ or sha(record) != pin or sha(TRIAL) != trial:
        raise ValueError("Training closure is not authenticated")
    info = read(record)
    plan = read(TRIAL)
    file = folder / "weights.safetensors"
    assert info["job"]["arm"] == arm and info["job"]["trial"] == trial
    assert (
        info["step"]
        == info["job"]["total"]
        == (plan["pretrain"] if arm == task.DRAW else PERIOD * plan["traversals"])
    )
    assert info["parameters"] == task.COUNT and info["file"] == str(file)
    assert info["history"] == sha(folder / "history.json")
    reader = Reader.load(
        file, arm="fixed" if arm == task.DRAW else arm, checksum=info["weights"], device=device
    )
    assert io.signature(reader.layer) == info["final"]
    return reader


class Windows:
    def __init__(self, info, count, device):
        self.keys, self.order = draw.shuffled(info, count)
        assert self.order["bytes_sha256"] == ORDERS[count]
        for group in draw.PINNED:
            a = self.order["groups"][group]
            assert a["unique"] == a["available"] and a["repeated"] == 0
        assert all(a["unique"] > 0 for a in self.order["groups"].values())
        self.pages = images.Pages(lexicon()[0], "fit")
        self.views = images.Images.load(device)
        assert self.pages.source.binary == info["fit"]["binary"]

    def task(self, step, pretrain):
        if pretrain:
            sites = self.keys[step - 1]
            width = task.MICRO
            seed = 2 * (step - 1)
        else:
            width = task.PRACTICE
            num = step // task.EVERY - 1
            sites = self.keys.reshape(-1)[num * width : (num + 1) * width]
            assert len(sites) == width
            seed = 5_000_000 + num

        def prepare(j):
            positions = draw.unpack(sites[j * width : (j + 1) * width])
            return images.fetch(self.views, self.pages.pull(positions), seed + j)

        return prepare


def artist(device):
    base = io.plan.prev.audit
    source = base.train.FOLDER / read(base.train.FINAL)["selected"]["file"]
    assert sha(source) == read(base.RECEIPT)["weights"]
    mentor = Painter()
    mentor.load_state_dict(load_file(str(source)), strict=True)
    return mentor.to(device).requires_grad_(False).eval()


class Lesson:
    def __init__(self, pretrain, count, projection, device):
        self.pretrain = pretrain
        info = io.plan.data.authenticated(io.plan.SOURCE)
        self.windows = Windows(info, count, device)
        self.mentor = self.course = self.targets = None
        if pretrain:
            self.mentor = artist(device)
        else:
            _, rows = index.certify(INDEX)
            r = teacher.certify(projection, INDEX)
            assert len(rows) == r["rows"]
            self.targets = task.Sketches.load(r, rows, device)
            self.course = original.course(device)
            assert len(self.course[0]) == PERIOD

    def step(self, net, opt, i, total, at=None):
        if self.pretrain:
            return task.update(
                net, opt, i, total, mentor=self.mentor, practice=self.windows.task(i, True)
            )
        pos = at if at is not None else 1 + (i - 1) % PERIOD
        batch = previous.data(self.course, pos)
        tag, _, _, new = self.course[0][pos - 1]
        y = self.targets.gather(tag, new, batch[0])
        stamps = self.windows.task(i, False) if i % task.EVERY == 0 else None
        return task.update(net, opt, i, total, read=(batch, y), practice=stamps)


def describe(arm, record, n, first):
    names = [*(task.READ if arm != task.DRAW else ()), *task.METRICS, "norm"]
    x = dict(zip(names, record.tolist(), strict=True))
    output = dict(norm=x["norm"] / n)
    draws = n if arm == task.DRAW else (first + n - 1) // task.EVERY - (first - 1) // task.EVERY
    if draws:
        output["restoration"] = dict(
            steps=draws,
            loss=x["loss"] / draws,
            probes=int(x["valid"]),
            clean=x["clean_exact"] / max(1, x["valid"]),
            teacher_kl=x["teacher_kl"] / max(1, x["valid"]),
        )
        for field in ("hidden", "visible"):
            output["restoration"][field] = dict(
                n=int(x[field]),
                exact=int(x[field + "_exact"]),
                rate=x[field + "_exact"] / max(1, x[field]),
                pixel_mse=x[field + "_pixel"] / max(1, x[field]),
                nll=x[field + "_nll"] / max(1, x[field]),
            )
    if arm != task.DRAW:
        weight = x["weight"]
        assert weight > 0 and min(x["remaining"], x["variation"]) >= -1e-4 * weight
        assert abs(x["remaining"] + x["variation"] - x["cost"]) < 1e-5 * weight
        denom = x["examples"]
        output.update(
            examples=int(denom),
            cells=int(x["cells"]),
            paired=int(x["pairs"]),
            exact=int(x["exact"]),
            rate=x["exact"] / denom,
            nll=x["nll"] / denom,
            both=int(x["both"]),
            same=int(x["same"]),
            hellinger=x["hellinger"] / max(1, x["pairs"]),
            supervised=x["supervised"] / n,
            total=x["total"] / n,
            mask=int(x["masked"]),
            eligible=int(x["eligible"]),
            target_fields=weight,
            geometry=x["variation"] / weight,
            excess=x["remaining"] / weight,
            distance=x["cost"] / weight,
            mean_cosine=x["addressed"] / weight,
            outside_share=x["fraction_distributed"] / x["cells"],
            entropy_nats=x["distribution_entropy"] / x["cells"],
            sites=int(x["active_sites"]),
        )
    return output


def measure(run, stage, pin):
    pretrain = stage == task.DRAW
    torch.cuda.reset_peak_memory_stats()
    sources = Lesson(pretrain, max(ORDERS), pin, run.device)
    net, opt = task.initialize(stage, run.device)
    cap = max(ORDERS) if pretrain else 3 * PERIOD
    initial = io.signature(net)
    peaks = []
    if not pretrain:
        largest = {}
        for i, (tag, width, _, rows) in enumerate(sources.course[0], 1):
            largest[tag] = max(largest.get(tag, (-1, -1)), (int(width) * (64 + len(rows)), i))
        for tag, (_, i) in sorted(largest.items()):
            _, width, _, rows = sources.course[0][i - 1]
            out = sources.step(net, opt, len(peaks) + 1, cap, i)
            peaks.append(dict(tag=tag, width=int(width), rows=len(rows), batch=i, norm=float(out[-1])))
    for i in range(1, 17):
        sources.step(net, opt, i, cap)
    torch.cuda.synchronize()
    clock = perf_counter()
    count = 96
    acc = 0
    for pos in range(count):
        at = None if pretrain else 1 + pos * PERIOD // count
        acc = acc + sources.step(net, opt, pos + 17, cap, at)
    torch.cuda.synchronize()
    elapsed = perf_counter() - clock
    peak = torch.cuda.max_memory_allocated()
    assert io.signature(net) != initial
    reset, _ = task.initialize(stage, run.device)
    assert io.signature(reset) == initial
    return dict(
        stage=stage,
        initial=initial,
        steps=count,
        seconds=elapsed,
        per_update=elapsed / count,
        parameters=reset.model.size(),
        reset=True,
        peak=peak,
        longest=peaks,
        training=describe(stage, acc, count, 17),
    )


def limits(pretrain, qa):
    if not (0 < pretrain < 100 and 0 < qa < 100):
        raise ValueError("Nonpositive or implausible update time")
    n = max(ORDERS) if pretrain * max(ORDERS) <= 95 * 60 else min(ORDERS)
    unit = PERIOD * len(ARMS) * qa
    epochs = 3 if 3 * unit <= 160 * 60 else 2 if 2 * unit <= 160 * 60 else 1
    return dict(
        pretrain=n,
        traversals=epochs,
        projection=dict(
            pretrain=n * pretrain, reading=epochs * unit, seconds=n * pretrain + epochs * unit
        ),
    )


def trial(pin):
    if TRIAL.exists():
        raise FileExistsError("Keep the original preflight")
    bounds(20, True)
    start = perf_counter()
    b = signature(pin)
    with job(0.78) as run:
        assert run.world == 1
        power = energy(run.gpus)
        probes = {}
        for name in (task.DRAW, "aligned"):
            probes[name] = measure(run, name, pin)
            print("timed", name, probes[name]["per_update"], probes[name]["peak"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        budget = limits(*(probes[k]["per_update"] for k in (task.DRAW, "aligned")))
        assert (
            budget["projection"]["pretrain"] < 8500
            and budget["projection"]["reading"] / len(ARMS) < 8500
        )
        write(
            TRIAL,
            dict(
                bindings=b,
                checks=probes,
                **budget,
                cost=original.guard(start),
                before=power,
                after=energy(run.gpus),
                invocation=os.environ["INVOCATION_ID"],
            ),
        )
        print("timed and reset", budget, sha(TRIAL), flush=True)


def fit(trial, arm, parent=None, cursor=None):
    start = perf_counter()
    bounds(20, True)
    if sha(TRIAL) != trial:
        raise ValueError("Need the authenticated budget")
    outcome, folder = paths(arm)
    if outcome.exists() or (folder.exists() != bool(cursor)):
        raise FileExistsError("Need a fresh owner or an exact recovery cursor")
    pretrain = arm == task.DRAW
    if pretrain and parent not in (None, "none") or not pretrain and not parent:
        raise ValueError("Only QA needs the pretrain pin")
    budget = read(TRIAL)
    pin = budget["bindings"]["teacher"]
    assert signature(pin) == budget["bindings"]
    assert all(k["reset"] and k["parameters"] == task.COUNT for k in budget["checks"].values())
    steps = budget["pretrain"] if pretrain else PERIOD * budget["traversals"]
    parent = None if pretrain else parent
    with job(0.78) as run:
        assert run.world == 1
        before = energy(run.gpus)
        sources = Lesson(pretrain, budget["pretrain"], pin, run.device)
        state_in = None if pretrain else restore(task.DRAW, parent, trial).layer.state_dict()
        model, opt = task.initialize(arm, run.device, state_in)
        state_key = io.signature(model.model)
        if pretrain:
            assert io.signature(model) == budget["checks"][task.DRAW]["initial"]
        else:
            assert state_key == read(paths(task.DRAW)[0])["final"]
            assert sum(x.numel() for x in model.predictor.parameters()) == 65920
        initial = io.signature(model)
        meta = dict(
            arm=arm,
            trial=trial,
            teacher=pin,
            seed=task.SEED,
            total=steps,
            parameters=task.COUNT,
            parent=parent,
            initial_model=state_key,
            initial=initial,
            windows=sources.windows.order,
            torch=str(torch.__version__),
        )
        if cursor:
            if sha(folder / "cursor.json") != cursor:
                raise ValueError("Supply the external cursor checksum")
            state = io.resume(folder, model, opt, meta)
        else:
            folder.mkdir(parents=True)
            state = dict(job=meta, step=0, history=[], runs=[])
        event = dict(
            invocation=os.environ["INVOCATION_ID"],
            device=run.gpus[0],
            start=state["step"],
            before=before,
            cursor=cursor,
        )
        state["runs"].append(event)
        torch.cuda.synchronize()
        clock = perf_counter()
        subtotal = 0
        for step in range(state["step"] + 1, steps + 1):
            subtotal = subtotal + sources.step(model, opt, step, steps)
            if step % 128 and step < steps and (pretrain or step % PERIOD):
                continue
            old = state["step"]
            stat = describe(arm, subtotal, step - old, old + 1)
            use = original.guard(start)
            now = perf_counter()
            state["history"].append(dict(first=old + 1, last=step, seconds=now - clock, **stat))
            state["step"] = step
            if pretrain:
                line = stat["restoration"]["hidden"]
                digests = [
                    round(line["nll"], 4),
                    round(line["rate"], 4),
                    round(stat["restoration"]["visible"]["rate"], 4),
                ]
            else:
                digests = [
                    round(stat[k], 4) for k in ("nll", "rate", "geometry", "excess", "outside_share")
                ]
            print(
                "learn",
                arm,
                step,
                *digests,
                round(now - clock, 2),
                use["allocated"],
                round(now - start, 1),
                flush=True,
            )
            if step % 1024 == 0 or step == steps or not pretrain and step % PERIOD == 0:
                torch.cuda.synchronize()
                io.save(folder, model, opt, state)
                write(folder / "progress.json", state["history"][-1])
            subtotal = 0
            clock = perf_counter()
        history = state["history"]
        assert history[0]["first"] == 1 and history[-1]["last"] == steps == state["step"]
        assert all(x["last"] + 1 == y["first"] for x, y in zip(history, history[1:]))
        assert io.signature(model.model) != state_key
        if pretrain:
            assert not model.model.field.grouping.choice.weight.count_nonzero()
        else:
            assert sum(h["examples"] for h in history) == 472448 * budget["traversals"]
            assert (
                sum(h["cells"] for h in history)
                == budget["bindings"]["total"]["more"] * budget["traversals"]
            )
            assert bool(model.model.field.grouping.choice.weight.count_nonzero()) == (arm != "fixed")
        snap = read(folder / "cursor.json")
        assert snap["step"] == steps and snap["tensors"] == io.signature(model)
        assert sha(folder / snap["file"]) == snap["checkpoint"]
        historyfile = folder / "history.json"
        write(historyfile, history)
        file = folder / "weights.safetensors"
        save_file(io.weights(model.model), str(file))
        digest = sha(file)
        final = io.signature(model.model)
        assert (
            io.signature(Reader.load(file, checksum=digest, arm="fixed" if pretrain else arm).layer)
            == final
        )
        event.update(after=energy(run.gpus), cost=original.guard(start))
        draws = sum(h.get("restoration", {}).get("steps", 0) for h in history)
        assert draws == (steps if pretrain else steps // task.EVERY)

        def total(name):
            return sum(h.get(name, 0) for h in history)

        payload = dict(
            job=meta,
            step=steps,
            runs=state["runs"],
            parameters=task.COUNT,
            examples=total("examples"),
            paired=total("paired"),
            cells=total("cells"),
            visual_positions=draws * (draw.BATCH if pretrain else task.PRACTICE) * images.WINDOW,
            time_updates=total("seconds"),
            final=final,
            weights=digest,
            file=str(file),
            bytes=file.stat().st_size,
            history=sha(historyfile),
            cursor=sha(folder / "cursor.json"),
            checkpoint=snap["checkpoint"],
            last=history[-1],
        )
        if not pretrain:
            denom = total("target_fields")
            payload["forecast"] = dict(
                **{
                    k: sum(h["target_fields"] * h[k] for h in history) / denom
                    for k in ("distance", "geometry", "excess", "mean_cosine")
                },
                fields=denom,
                eligible=total("eligible"),
                masked=total("mask"),
                mean_outside_share=sum(h["cells"] * h["outside_share"] for h in history)
                / total("cells"),
            )
        write(outcome, payload)
        print("terminal", arm, steps, digest, sha(outcome), flush=True)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"trial": trial, "fit": fit}[command](*args)
