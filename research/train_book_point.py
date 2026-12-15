"""Paired, terminal-only comparisons of a full-page visual relation reader."""

from __future__ import annotations
from time import perf_counter
import sys
import os
import math
import torch
from safetensors.torch import load_file, save_file

from radial.ilm.point import Point
from radial.ilm.point_learning import Apprentice, optimizer, update
from research import ilm_book_training as plan
from research import train_stream_glance as tools
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.ilm_book_addresses import read, write, sha, check, resources, commit


def cost(start, cuda):
    data = resources()
    seconds = perf_counter() - start
    allocated = reserved = 0
    if cuda:
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    check(allocated < 14 << 30 and seconds < 10800, "compute limit")
    check(
        data["max"] <= (17 if cuda else 5) << 30 and not data["swap.max"] and not data["swap.peak"],
        "host envelope",
    )
    return dict(seconds=seconds, allocated=allocated, reserved=reserved, **data)


def register(pin, training, assessment):
    start = perf_counter()
    check(
        sha(plan.TRAINING) == training and sha(plan.MEASURE) == assessment and not plan.REG.exists(),
        "reservation",
    )
    m = plan.manifest(pin)
    write(plan.REG, m)
    print(sha(plan.REG), m["steps"], m["asks"], m["counts"], cost(start, False))


def summary(values):
    p, q, count, hidden, m, n, hit, pos, refused, neg, r, s = values
    check(all(math.isfinite(t) for t in values) and min(pos, neg, n) > 0, "bad update")
    return dict(
        loss=p,
        aux=q,
        regions=count,
        masked=hidden,
        head=m / n,
        both=hit / pos,
        absence=refused / neg,
        grad=r,
        extra=s,
    )


def train(pin, *modes):
    start = perf_counter()
    check(pin and sha(plan.REG) == pin and len(set(modes)) == len(modes), "registration")
    for t in modes:
        check(not plan.paths(t)[0].exists(), "already complete")
    with job(0.56) as owner:
        check(len(modes) == owner.world and torch.get_num_threads() == 1, "allocation")
        mode = modes[owner.rank]
        card, folder = plan.paths(mode)
        record = read(plan.REG)
        check(record == plan.manifest(record["ledger"]), "changed registration")
        rows = plan.fit_pages(plan.inputs(record["ledger"]))
        work = list(plan.steps(rows))
        check(commit(work) == record["plan"], "different lesson order")
        total = len(work)
        torch.manual_seed(record["seed"])
        pupil = Apprentice(mode).to(owner.device)
        opt = optimizer(pupil, True)
        base = tools.signature(pupil.model)
        tags = dict(mode=mode, registration=pin, initial=base, total=total, torch=str(torch.__version__))
        if folder.exists():
            state = tools.resume(folder, pupil, opt, tags)
        else:
            folder.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, runs=[], history=[])
        session = dict(
            physical=owner.gpus[owner.rank],
            rank=owner.rank,
            runs=list(modes),
            invocation=os.environ["INVOCATION_ID"],
            start=state["step"],
            energy_before=energy([owner.gpus[owner.rank]]),
        )
        state["runs"].append(session)
        data = [plan.load(r, owner.device) for r in rows]
        select = [torch.tensor(x, dtype=torch.long, device=owner.device) for _, _, x in work]
        torch.cuda.synchronize()
        owner.barrier()
        began = last = perf_counter()
        tally = None
        total_views = sum(len(j) for _, _, j in work)
        print(mode, "admitted", total, total_views, cost(start, True), flush=True)
        for i in range(state["step"] + 1, total + 1):
            epoch, j, which = work[i - 1]
            lesson = data[j].batch(select[i - 1])
            v = update(pupil, opt, lesson, i, total)
            tally = v.double() if tally is None else tally + v
            if i % 128 and i != total:
                continue
            desc = summary((tally / (i - state["step"])).tolist())
            now = perf_counter()
            usage = cost(start, True)
            delta = now - last
            print(
                mode,
                i,
                epoch + 1,
                *(round(desc[k], 5) for k in ("loss", "both", "absence", "aux")),
                round(delta, 2),
                usage["allocated"],
                flush=True,
            )
            state["history"].append(dict(step=i, first=state["step"] + 1, seconds=delta, **desc))
            state["step"] = i
            tally = None
            if i % 1024 == 0 or i == total:
                tools.save(folder, pupil, opt, state)
            last = now
        torch.cuda.synchronize()
        session.update(
            end=total, seconds=perf_counter() - began, energy_after=energy([owner.gpus[owner.rank]])
        )
        write(folder / "progress.json", state["history"])
        file = folder / "weights.safetensors"
        final = tools.signature(pupil.model)
        if not file.exists():
            save_file(tools.weights(pupil.model), str(file))
        restored = Point(mode == "learned")
        restored.load_state_dict(load_file(str(file)), strict=True)
        check(tools.signature(restored) == final and final != base, "restore terminal")
        check(len(state["history"]) == (total + 127) // 128, "incomplete record")
        check(sha(plan.REG) == pin and record == plan.manifest(record["ledger"]), "input drift")
        proof = dict(
            mode=mode,
            registration=pin,
            steps=total,
            views=total_views,
            weights=sha(file),
            bytes=file.stat().st_size,
            initial=base,
            final=final,
            parameters=record["counts"][mode],
            first=state["history"][0],
            last=state["history"][-1],
            progress=sha(folder / "progress.json"),
            sessions=state["runs"],
            train_seconds=sum(r["seconds"] for r in state["history"]),
            cost=cost(start, True),
        )
        write(card, proof)
        plan.confirm(pin, mode, sha(card))
        print(mode, sha(card), proof["weights"], proof["cost"], flush=True)


if __name__ == "__main__":
    {"register": register, "train": train}[sys.argv[1]](*sys.argv[2:])
