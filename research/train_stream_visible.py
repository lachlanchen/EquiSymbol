"""Train the visual answer decoder with the verified terminal page encoder."""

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
from research import stream_visible_loop as loop
from research import measure_stream_visible as probe
from research.train_stream_pages import state_hash
from research.train_stream_corpus import energy

CODE = "research/train_stream_visible.py"
HOME = z.data.HERE / "writer"
LOG = HOME / "progress.json"
LAST = HOME / "latest.json"
SCHEDULE = z.data.PUBLIC / "schedule.json"
CURVE = z.data.PUBLIC / "curve.json"
FIT = z.data.PUBLIC / "fit.json"


def digest(values):
    v = np.ascontiguousarray(values)
    return hashlib.sha256(memoryview(v).cast("B")).hexdigest()


def verify_trials(batches, replay, pins):
    ids = []
    for boards, pin in enumerate(pins, 1):
        path = probe.path(boards)
        if sha(path) != pin:
            raise ValueError("Use the externally recorded check")
        info = read(path)
        if (
            info["plan"] != batches
            or info["replay"] != replay
            or info["retained"] is not False
            or len(info["gpus"]) != boards
            or info["code"] != loop.sources()
            or info["updates"] < probe.TIMED * 5
        ):
            raise ValueError("Run both physical trials with this exact implementation")
        ids.append(info)
    if (
        len(ids) != 2
        or ids[0]["first"] != ids[1]["first"]
        or ids[0]["parameters"] != ids[1]["parameters"]
    ):
        raise ValueError("The trials must begin identically")
    for a, b in zip(ids[0]["trace"], ids[1]["trace"], strict=True):
        if a["counts"] != b["counts"] or [r[:3] for r in a["batches"]] != [r[:3] for r in b["batches"]]:
            raise ValueError("Different physical trials")
    return ids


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


def plan(owner, batches, replay, first, second):
    if FIT.exists():
        raise FileExistsError(FIT)
    if owner.master:
        z.seal(batches)
    owner.barrier()
    a, b = verify_trials(batches, replay, [first, second])
    selected, estimate = z.select(z.stages(), [x["mean"] for x in b["trace"][2:]])
    if estimate != b["projection"]:
        raise ArithmeticError("Different measured budget")
    checks, saves = cutoffs(len(selected.batch))
    note = dict(
        design=z.POLICY,
        code={CODE: sha(CODE), **loop.sources()},
        batches=batches,
        replay=replay,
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
    if owner.master:
        HOME.mkdir(exist_ok=True)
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
            "all actions,draw,lift,stop,whole",
            *(
                None if info[k] is None else round(info[k], 6)
                for k in ("agreement", "spelling", "address", "end", "all")
            ),
            flush=True,
        )


def train(owner, *params):
    begin = perf_counter()
    startboard = energy(owner.gpus)
    batch, meta, pin = plan(owner, *params)
    n = len(batch.batch)
    dev = z.load_table(z.TABLE, "dev")
    model = loop.Materials.load(owner, meta["replay"])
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


def main(batches, replay, one, two):
    if not __debug__:
        raise RuntimeError("Checks are mandatory")
    with job(probe.BUDGET) as owner:
        train(owner, batches, replay, one, two)


if __name__ == "__main__":
    main(*sys.argv[1:])
