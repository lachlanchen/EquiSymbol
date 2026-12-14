"""Train a reciprocal or separately projected pen on a shared exposure schedule."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import os
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
import hashlib
import numpy as np
import torch
from safetensors.torch import save_file

from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research import schedule_stream_visible as z
from research import stream_cursive_loop as loop
from research import measure_stream_cursive as probe
from research.train_stream_pages import state_hash
from research.train_stream_corpus import energy

CODE = "research/train_stream_cursive.py"


def paths(arm):
    global HOME, LOG, LAST, SCHEDULE, CURVE, FIT
    if arm not in loop.ARMS:
        raise ValueError("Unknown pen")
    HOME = loop.PRIVATE / arm
    LOG = HOME / "progress.json"
    LAST = HOME / "latest.json"
    folder = loop.PUBLIC / arm
    SCHEDULE = folder / "schedule.json"
    CURVE = folder / "curve.json"
    FIT = folder / "fit.json"


def digest(values):
    v = np.ascontiguousarray(values)
    return hashlib.sha256(memoryview(v).cast("B")).hexdigest()


def verify_trials(arm, sheet_pin, pins):
    if arm not in loop.ARMS or len(pins) != 2:
        raise ValueError("Need two probes")
    trials = []
    for boards, pin in enumerate(pins, 1):
        path = probe.path(boards)
        if sha(path) != pin:
            raise ValueError("Use the externally authenticated gradient probe")
        trial = read(path)
        if (
            trial["plan"] != loop.BATCHES
            or trial["sheet"] != sheet_pin
            or trial["design"] != loop.REG
            or trial["retained"] is not False
            or trial["replay"] != loop.REPLAY
            or len(trial["gpus"]) != boards
            or trial["code"] != loop.sources()
            or trial["gradient"] != sha(probe.data(boards))
            or not 0 <= trial["checks"]["tied_sum"]["relative"] <= 1e-4
            or any(x["updates"] < probe.TIMED * 5 for x in trial["arms"].values())
        ):
            raise ValueError("Incompatible timings or gradient mismatch")
        trials.append(trial)
    if (
        trials[1]["reference"] != pins[0]
        or not 0 <= trials[1]["checks"]["single_vs_two"]["relative"] <= 1e-4
    ):
        raise ValueError("Incompatible one and two card runs")
    base = trials[0]["arms"][arm]
    for t in trials:
        for key in loop.ARMS:
            run = t["arms"][key]
            if (
                run["first"] != trials[0]["arms"][key]["first"]
                or run["parameters"] != trials[0]["arms"][key]["parameters"]
                or run["encoder"] != base["encoder"]
            ):
                raise ValueError("The trials must start identically across devices")
            for a, b in zip(base["trace"], run["trace"], strict=True):
                if a["counts"] != b["counts"] or [r[:3] for r in a["batches"]] != [
                    r[:3] for r in b["batches"]
                ]:
                    raise ValueError("Different timing examples")
    return base, trials[1]["arms"]


def choose(bank, dual):
    estimates = {}
    for arm in loop.ARMS:
        seconds = np.array([x["mean"] for x in dual[arm]["trace"][2:]])
        if len(seconds) != len(bank) or not (np.isfinite(seconds) & (seconds > 0)).all():
            raise ValueError("Require timed layers")
        estimates[arm] = [len(b.batch) * float(s) for b, s in zip(bank, seconds, strict=True)]
    totals = np.stack([np.cumsum(e) for e in estimates.values()])
    worst = totals.max(axis=0)
    n = int((worst <= loop.SECONDS).sum())
    matched = n > 0
    if not matched:
        n = int((totals[0] <= loop.SECONDS).sum())
    if not n:
        raise ValueError("The tied fit cannot complete an entire layer")
    chosen = z.merge(bank[:n])
    return chosen, dict(
        stages=n,
        matched=matched,
        projected=estimates,
        seconds=float(worst[n - 1] if matched else totals[0, n - 1]),
        **chosen.describe(),
    )


def cutoffs(total):
    # Every retained diagnostic is a report boundary. No early selection.
    full = total // loop.PERIOD
    monitor = {0, total}
    monitor.update(min(total, n) for n in (128, 512, 1024, 2048))
    monitor.update(loop.PERIOD * (i * full // 20) for i in range(1, 21))
    exports = {total}
    exports.update(loop.PERIOD * (i * full // 4) for i in range(1, 4))
    exports.discard(0)
    return sorted(monitor), sorted(exports)


def plan(owner, arm, sheet_pin, first, second):
    paths(arm)
    if owner.world != 2 or FIT.exists():
        raise ValueError("Use two boards and a new training destination")
    if owner.master:
        loop.seal(sheet_pin)
    owner.barrier()
    a, dual = verify_trials(arm, sheet_pin, [first, second])
    selected, estimate = choose(z.stages(), dual)
    if not estimate["matched"] and arm != "tied":
        raise ValueError("The second fit exceeds the paired budget")
    checks, saves = cutoffs(len(selected.batch))
    note = dict(
        design=loop.REG,
        baseline=loop.BASELINE,
        arm=arm,
        sheet=sheet_pin,
        initial_seed=loop.learn.model.SEED,
        code={CODE: sha(CODE), **loop.sources()},
        batches=loop.BATCHES,
        replay=loop.REPLAY,
        trials=[first, second],
        encoder=a["encoder"],
        first=a["first"],
        seed=z.SEED,
        selection=estimate,
        parameters=a["parameters"],
        frozen_reader=a["frozen_reader"],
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
    if estimate["stages"] == len(loop.STAGES):
        previous = read(z.data.PUBLIC / "schedule.json")
        for key in ("rows", "updates"):
            if previous[key] != note[key]:
                raise ValueError("Different five-layer schedule")
    if owner.master:
        HOME.mkdir(parents=True, exist_ok=True)
        if not SCHEDULE.exists():
            write(SCHEDULE, note)
    owner.barrier()
    if read(SCHEDULE) != note:
        raise ValueError("Different plan on disk")
    return selected, note, sha(SCHEDULE)


def dump(m, n):
    mark = probe.fingerprint(m)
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
    info = loop.monitor(m, dev)
    entry = dict(step=state["step"], summary=info)
    state["assessments"].append(entry)
    if m.owner.master:
        print(
            "dev",
            state["step"],
            "all actions,draw,lift,stop,whole,own draw,own whole",
            *(
                None if info[k] is None else round(info[k], 6)
                for k in ("agreement", "spelling", "address", "end", "all", "own_label", "own_complete")
            ),
            flush=True,
        )


def train(owner, *params):
    begin = perf_counter()
    startboard = energy(owner.gpus)
    batch, meta, pin = plan(owner, *params)
    n = len(batch.batch)
    dev = z.load_table(z.TABLE, "dev")
    model = loop.Materials.load(owner, meta["arm"], meta["sheet"])
    if (
        model.weights != meta["encoder"]
        or model.writer.sizes() != meta["parameters"]
        or probe.fingerprint(model) != meta["first"]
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
        stat = loop.update(model, batch, step - 1, step, speeds)
        if total is None:
            total = stat
        else:
            total.add_(stat)
        if step % loop.PERIOD and step != n:
            continue
        torch.cuda.synchronize()
        cost = perf_counter() - clock
        subset = batch.subset(slice(anchor, step))
        result = loop.accumulated(owner, total, subset)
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
    if probe.fingerprint(model) != final["tensors"]:
        raise ValueError("Changed terminal model")
    session.update(step=n, end=energy(owner.gpus), cost=loop.cost(owner, begin))
    if owner.master:
        assert sha(SCHEDULE) == pin and meta["code"] == {CODE: sha(CODE), **loop.sources()}
        assert all(sha(HOME / e["file"]) == e["weights"] for e in state["exports"])
        counts = {k: sum(b["rows"][k] for b in state["batches"]) for k in batch.describe()}
        assert counts == batch.describe()
        write(CURVE, state)
        write(
            FIT,
            dict(
                schedule=pin,
                design=loop.REG,
                arm=meta["arm"],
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
                frozen_reader=meta["frozen_reader"],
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


def main(arm, sheet, one, two):
    if not __debug__:
        raise RuntimeError("Checks are mandatory")
    with job(probe.BUDGET) as owner:
        train(owner, arm, sheet, one, two)


if __name__ == "__main__":
    main(*sys.argv[1:])
