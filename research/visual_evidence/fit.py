"""Two matched continuations from the terminal Interaction weights."""

from __future__ import annotations

import os
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from research.reading_transfer import train as parent
from research.stream_legend import sha, read, write
from . import course as c, project
from .sources import PUBLIC, PRIVATE


RULE = "2fb8fb3123bfbf437c621db6af0ceb277f92d4d543cd0c06ae946719ab919c46"
ORIGINAL = "75030e221b69f65c4dc002dc36e393cc75d2b122003353ddbc8ea53dc84ff682"
FILES = tuple(
    sorted(
        {
            *parent.FILES,
            "research/reading_transfer/batches.py",
            "research/visual_evidence/course.py",
            "research/visual_evidence/fit.py",
            "equisymbol/evidence.py",
            "research/visual_evidence/calibrate.py",
        }
    )
)
SYSTEMS = ("original", *c.ARMS)


def paths(arm):
    if arm not in c.ARMS:
        raise ValueError("Unknown training arm")
    return PUBLIC / (arm + ".json"), PRIVATE / arm


def setup(rule, prior, projection):
    if not __debug__ or rule != RULE or prior != ORIGINAL or sha(PUBLIC / "learning.md") != rule:
        raise ValueError("Unverified learning plan")
    path, root = parent.paths("interaction")
    if sha(path) != prior:
        raise ValueError("Start from the signed Interaction reader")
    d = read(path)
    assert sha(root / "weights.safetensors") == d["weights"]
    plan = project.verify(projection)
    photos = project.printset.verify(plan["views"])
    assert photos["population"] == plan["population"]
    assert sorted(plan["languages"]) == ["en", "zh"]
    return dict(
        rule=rule,
        prior=prior,
        projection=projection,
        views=plan["views"],
        population=plan["population"],
        initial=d["final"],
        weights=d["weights"],
        alphabet=plan["alphabet"],
        code={p: sha(p) for p in FILES},
        passes=c.PASSES,
        chinese_repeat=c.CHINESE,
        seed=c.batches.SEED,
    )


def verify(pin, arm):
    out, d = paths(arm)
    if not __debug__ or sha(out) != pin:
        raise ValueError("Missing trained model receipt")
    record = read(out)
    b = record["job"]["bindings"]
    if (
        record["job"]["arm"] != arm
        or b["rule"] != RULE
        or b["prior"] != ORIGINAL
        or sha(d / "weights.safetensors") != record["weights"]
        or record["step"] != record["job"]["schedule"]["steps"] * c.PASSES
        or record["job"]["measure"]["initial"] != b["initial"]
        or record["queries"] != record["job"]["schedule"]["exposures"] * c.PASSES
    ):
        raise ValueError("Incomplete training record")
    return record


def read_model(arm, pin, device):
    if arm == "original":
        if pin != ORIGINAL:
            raise ValueError("Unknown comparison model")
        return parent.restore("interaction", pin, device)
    receipt = verify(pin, arm)
    net = parent.shared.Reader.load(
        paths(arm)[1] / "weights.safetensors", arm="shared", checksum=receipt["weights"], device=device
    )
    assert parent.io.signature(net.layer) == receipt["final"]
    assert parent.learning.backbone(net.layer) == receipt["job"]["measure"]["stationary"]
    return net


def main(arm, rule, prior, projection, cursor=None):
    start = perf_counter()
    parent.bounds(20, True)
    out, folder = paths(arm)
    if out.exists() or folder.exists() != bool(cursor):
        raise FileExistsError("Keep complete and interrupted training runs")
    bind = setup(rule, prior, projection)
    with parent.job(0.74) as run:
        assert run.world == 1
        before = parent.energy(run.gpus)
        bank = torch.from_numpy(np.load(project.BASE / "bank.npy", allow_pickle=False)).to(run.device)
        assert bank.shape == (bind["alphabet"]["distinct"] + 1, 384)
        data = c.Course("train", run.device)
        model = read_model("original", prior, run.device).layer
        opt = parent.learning.configure(model)
        spec = parent.options(model, opt)
        assert spec["initial"] == bind["initial"]
        total = data.length * c.PASSES
        schedule = data.signature()
        assert schedule["exposures"] == 80678 + 2470 * c.CHINESE
        meta = dict(
            arm=arm, bindings=bind, torch=str(torch.__version__), measure=spec, schedule=schedule
        )
        if cursor:
            if sha(folder / "cursor.json") != cursor:
                raise ValueError("Authenticate the recovery cursor")
            state = parent.io.resume(folder, model, opt, meta)
        else:
            folder.mkdir()
            state = dict(job=meta, step=0, history=[], runs=[])
        run_data = dict(
            invocation=os.environ["INVOCATION_ID"], start=state["step"], before=before, cursor=cursor
        )
        state["runs"].append(run_data)
        print("start", arm, total, spec["active"], spec["initial"], flush=True)
        block = 0
        last = perf_counter()
        for i in range(state["step"], total):
            step = i + 1
            block = block + c.update(model, opt, bank, data[i], step, total, arm)
            if step % 128 and step % data.length:
                continue
            row = c.progress(block, step - state["step"])
            cost = parent.guard(start)
            assert cost["wall_seconds"] < 3600
            clock = perf_counter()
            state["history"].append(
                dict(first=state["step"] + 1, last=step, seconds=clock - last, **row)
            )
            state["step"] = step
            print(
                "fit",
                arm,
                step,
                total,
                round(row["nll"], 5),
                row["right_without_threshold"],
                row["absent"],
                cost["allocated"],
                round(clock - start, 2),
                flush=True,
            )
            if step % 1024 == 0 or step % data.length == 0:
                parent.io.save(folder, model, opt, state)
            last = perf_counter()
            block = 0
        history = state["history"]
        assert history[0]["first"] == 1 and history[-1]["last"] == total
        assert all(x["last"] + 1 == y["first"] for x, y in zip(history, history[1:]))
        assert sum(x["queries"] for x in history) == schedule["exposures"] * c.PASSES
        assert sum(x["absent"] for x in history) == (27465 + 1409 * c.CHINESE) * c.PASSES
        assert parent.learning.backbone(model) == spec["stationary"]
        final = parent.io.signature(model)
        assert final != spec["initial"]
        weights = folder / "weights.safetensors"
        save_file(parent.io.weights(model), str(weights))
        pin = sha(weights)
        restored = parent.shared.Reader.load(
            weights, arm="shared", checksum=pin, device=run.device
        ).layer
        assert parent.io.signature(restored) == final
        assert parent.learning.backbone(restored) == spec["stationary"]
        assert bind == setup(rule, prior, projection)
        write(folder / "history.json", history)
        run_data["after"] = parent.energy(run.gpus)
        run_data["cost"] = parent.guard(start)
        assert run_data["cost"]["wall_seconds"] < 3600
        record = dict(
            job=meta,
            runs=state["runs"],
            step=total,
            queries=sum(x["queries"] for x in history),
            absent=sum(x["absent"] for x in history),
            weights=pin,
            bytes=weights.stat().st_size,
            final=final,
            history=sha(folder / "history.json"),
            cursor=sha(folder / "cursor.json"),
            last=history[-1],
        )
        write(out, record)
        assert verify(sha(out), arm) == record
        print("trained", pin, "terminal", sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
