"""Train a complete picture distribution on the compact writer schedule."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import os
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
import numpy as np
import torch
from safetensors.torch import save_file

from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research import schedule_stream_visible as z
from research import stream_cursive_loop as loop
from research import measure_stream_whole_ink as probe
from research import stream_whole_lesson as stepper
from research.train_stream_cursive import digest, cutoffs
from research.train_stream_pages import state_hash
from research.train_stream_corpus import energy

HOME = probe.local / "training"
LOG = HOME / "progress.json"
LAST = HOME / "latest.json"
SCHEDULE = probe.doc / "schedule.json"
CURVE = probe.doc / "curve.json"
FIT = probe.doc / "fit.json"


def choose(bank, trial, limit):
    seconds = np.array([v["mean"] for v in trial["trace"][2:]])
    if (
        len(seconds) != len(bank)
        or not (np.isfinite(seconds) & (seconds > 0)).all()
        or not 1 <= limit <= len(bank)
    ):
        raise ValueError("Verify exact measurements")
    estimates = seconds * np.array([len(b.batch) for b in bank])
    totals = np.cumsum(estimates)
    count = min(limit, int((totals <= loop.SECONDS).sum()))
    if not count:
        raise ValueError("No complete layer within the registered projection")
    selected = z.merge(bank[:count])
    return selected, dict(
        stages=count,
        matched=count == limit,
        projected=estimates.tolist(),
        seconds=float(totals[count - 1]),
        **selected.describe(),
    )


def control(pin, page):
    root = loop.PUBLIC / "tied"
    fit = read(root / "fit.json")
    if (
        not pin
        or sha(root / "fit.json") != pin
        or fit["sheet"] != page
        or fit["design"] != loop.REG
        or (
            sha(root / "schedule.json") != fit["schedule"]
            or fit["batches"] != loop.BATCHES
            or fit["arm"] != "tied"
            or fit["selected"]["step"] != fit["steps"]
        )
    ):
        raise ValueError("Bind terminal tied fit")
    spec = read(root / "schedule.json")
    assert spec["peak"] == loop.BASE and spec["clip"] == 1
    return spec


def plan(owner, page, atlas, one, two, tied):
    if not __debug__ or owner.world != 2 or FIT.exists():
        raise ValueError("Require two devices and a fresh fit")
    if owner.master:
        stepper.seal(page, atlas)
    owner.barrier()
    base = control(tied, page)
    prev = probe.read_probe(1, one, page, atlas)
    hardware = probe.read_probe(2, two, page, atlas)
    if hardware["previous"] != one or not 0 <= hardware["comparison"]["relative"] <= 1e-4:
        raise ValueError("Check gradient agreement")
    trial = hardware["run"]
    for k in ("first", "parameters", "weights"):
        assert trial[k] == prev["run"][k]
    assert trial["updates"] >= probe.control.TIMED * 5 and trial["first"] != trial["last"]
    selected, estimate = choose(z.stages(), trial, base["selection"]["stages"])
    checks, saves = cutoffs(len(selected.batch))
    note = dict(
        design=stepper.ink.PLAN,
        baseline=loop.BASELINE,
        arm="whole",
        sheet=page,
        atlas=atlas,
        control=tied,
        initial_seed=loop.learn.model.SEED,
        code=stepper.sources(),
        batches=loop.BATCHES,
        replay=loop.REPLAY,
        trials=[one, two],
        encoder=trial["weights"],
        first=trial["first"],
        seed=z.SEED,
        selection=estimate,
        parameters=trial["parameters"],
        rows=digest(selected.rows),
        updates=digest(selected.batch),
        peak=loop.BASE,
        devices=list(owner.gpus),
        checks=checks,
        retained=saves,
        clip=1.0,
        dtype="bfloat16",
        optimizer="AdamW",
    )
    if estimate["matched"]:
        for k in (
            "rows",
            "updates",
            "peak",
            "checks",
            "retained",
            "seed",
            "initial_seed",
            "optimizer",
            "dtype",
            "clip",
        ):
            if base[k] != note[k]:
                raise ValueError("Mismatch to registered control: " + k)
    if owner.master:
        HOME.mkdir(exist_ok=True, parents=True)
        if not SCHEDULE.exists():
            write(SCHEDULE, note)
    owner.barrier()
    if read(SCHEDULE) != note:
        raise ValueError("Different plan on disk")
    return selected, note, sha(SCHEDULE)


def dump(m, n):
    mark = probe.control.fingerprint(m)
    path = HOME / f"writer-{n:06}.safetensors"
    digest = None
    if m.owner.master:
        work = path.with_suffix(".temp")
        save_file(m.writer.state_dict(), str(work))
        digest = sha(work)
        if path.exists() and sha(path) != digest:
            raise RuntimeError("Refuse replacement of a different export")
        os.replace(work, path)
    return dict(step=n, tensors=mark, file=path.name, weights=m.owner.objects(digest)[0])


def path(n):
    return HOME / f"recovery-{n:06}"


def save(m, state):
    n = state["step"]
    old = read(LAST) if LAST.exists() else None
    if old is not None and (old["step"] >= n or old["schedule"] != state["schedule"]):
        raise ValueError("Check earlier restart point")
    with TemporaryDirectory(dir=HOME, prefix="optimizer-") as tmp:
        part = Path(tmp)
        file = part / "checkpoint.pt"
        torch.save(
            dict(model=m.writer.state_dict(), optimizer=m.optimizer.state_dict(), state=state), file
        )
        note = dict(schedule=state["schedule"], sha256=sha(file), step=n)
        write(part / "receipt.json", note)
        if path(n).exists():
            raise FileExistsError(path(n))
        part.rename(path(n))
    write(LAST, note)
    if old:
        prior = path(old["step"])
        if prior.parent != HOME or prior.is_symlink() or read(prior / "receipt.json") != old:
            raise RuntimeError("Check prior recovery")
        for f in ["checkpoint.pt", "receipt.json"]:
            (prior / f).unlink()
        prior.rmdir()


def resume(m, receipt, n):
    if not LAST.exists():
        return dict(schedule=receipt, step=0, batches=[], assessments=[], exports=[], sessions=[])
    spec = read(LAST)
    status = int(spec["step"])
    p = path(status)
    file = p / "checkpoint.pt"
    if (
        spec["schedule"] != receipt
        or status <= 0
        or status > n
        or (status % loop.BACKUP and status != n)
        or spec != read(p / "receipt.json")
        or sha(file) != spec["sha256"]
    ):
        raise ValueError("Lost recovery lineage")
    obj = torch.load(file, map_location="cpu", weights_only=True)
    state = obj["state"]
    if state["step"] != status or state["schedule"] != receipt:
        raise ValueError("Changed resume step")
    for export in state["exports"]:
        if sha(HOME / export["file"]) != export["weights"]:
            raise ValueError("Changed retained weights")
    m.writer.load_state_dict(obj["model"], strict=True)
    m.optimizer.load_state_dict(obj["optimizer"])
    return state


def assess(m, state, dev):
    info = stepper.monitor(m, dev)
    state["assessments"].append(dict(step=state["step"], summary=info))
    if m.owner.master:
        print(
            "dev",
            state["step"],
            "matched,path,all,missing",
            *[info[k] for k in ("agreement", "path", "all", "excluded")],
            flush=True,
        )


def train(owner, *params):
    begin = perf_counter()
    startboard = energy(owner.gpus)
    batch, meta, pin = plan(owner, *params)
    n = len(batch.batch)
    dev = z.load_table(z.TABLE, "dev")
    model = stepper.Materials.load(owner, meta["sheet"], meta["atlas"])
    if (
        model.weights != meta["encoder"]
        or model.writer.sizes() != meta["parameters"]
        or probe.control.fingerprint(model) != meta["first"]
    ):
        raise ValueError("Changed initialization")
    state = resume(model, pin, n)
    begin_at = state["step"]
    if len(set(owner.objects((begin_at, state_hash(model.writer))))) != 1:
        raise ValueError("Rank mismatch on resume")
    session = dict(invocation=os.environ.get("INVOCATION_ID"), start=begin_at, begin=startboard)
    state["sessions"].append(session)
    if owner.master:
        print("schedule", pin, meta["selection"], "from", begin_at, flush=True)
    if begin_at == 0:
        assess(model, state, dev)
    anchor = begin_at
    total = None
    clock = perf_counter()
    for step in range(begin_at + 1, n + 1):
        speeds = loop.rates(step, n)
        stat = stepper.step(model, batch, step - 1, step, n)
        if total is None:
            total = stat
        else:
            total.add_(stat)
        if step % loop.PERIOD and step != n:
            continue
        torch.cuda.synchronize()
        cost = perf_counter() - clock
        subset = batch.subset(slice(anchor, step))
        result = stepper.summary(owner.sum(total), subset, training=True)
        row = dict(step=step, seconds=cost, lr=speeds, rows=subset.describe(), train=result)
        state["batches"].append(row)
        state["step"] = step
        if owner.master:
            print(
                step,
                n,
                round(cost, 3),
                round(result["loss"], 4),
                round(result["agreement"], 5),
                "GPU",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
        if step in meta["checks"]:
            assess(model, state, dev)
        if step in meta["retained"]:
            state["exports"].append(dump(model, step))
        if not step % loop.BACKUP or step == n:
            session.update(step=step, end=energy(owner.gpus), cost=loop.cost(owner, begin))
            if owner.master:
                save(model, state)
                print("recovery", step, read(LAST)["sha256"], flush=True)
            owner.barrier()
        if owner.master:
            write(
                LOG,
                dict(
                    schedule=pin,
                    start=begin_at,
                    step=step,
                    total=n,
                    elapsed=perf_counter() - begin,
                    last=row,
                    recovery=read(LAST) if LAST.exists() else None,
                    monitor=state["assessments"][-1],
                ),
            )
        total = None
        anchor = step
        clock = perf_counter()
    if (
        state["step"] != n
        or [p["step"] for p in state["exports"]] != meta["retained"]
        or [p["step"] for p in state["assessments"]] != meta["checks"]
    ):
        raise ArithmeticError("Incomplete trajectory")
    final = state["exports"][-1]
    if probe.control.fingerprint(model) != final["tensors"]:
        raise ValueError("Changed terminal model")
    session.update(step=n, end=energy(owner.gpus), cost=loop.cost(owner, begin))
    if owner.master:
        assert sha(SCHEDULE) == pin and meta["code"] == stepper.sources()
        assert all(sha(HOME / e["file"]) == e["weights"] for e in state["exports"])
        counts = {k: sum(b["rows"][k] for b in state["batches"]) for k in batch.describe()}
        assert counts == batch.describe()
        write(CURVE, state)
        write(
            FIT,
            dict(
                schedule=pin,
                design=stepper.ink.PLAN,
                arm="whole",
                atlas=meta["atlas"],
                control=meta["control"],
                sheet=meta["sheet"],
                initial_seed=meta["initial_seed"],
                curve=sha(CURVE),
                steps=n,
                corpus=counts,
                batches=meta["batches"],
                replay=meta["replay"],
                seed=z.SEED,
                encoder=model.weights,
                settings=asdict(model.writer.cfg),
                parameters=model.writer.sizes(),
                reader_parameters_during_fit=0,
                selected=final,
                initial=state["assessments"][0],
                final=state["assessments"][-1],
                elapsed_train=sum(x["seconds"] for x in state["batches"]),
                sessions=state["sessions"],
                torch=str(torch.__version__),
                latest=read(LAST),
            ),
        )
        print("complete", n, sha(FIT), final, flush=True)


if __name__ == "__main__":
    with job(probe.control.BUDGET) as owner:
        train(owner, *sys.argv[1:])
