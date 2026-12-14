"""One controlled change to the paired visual reading course. No evaluation rows used."""

from __future__ import annotations
import os
from time import perf_counter
import sys

import torch
from safetensors.torch import load_file, save_file

from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from radial.stream_interval_votes import Votes, ARMS, W, SEED
from research import train_stream_parallel as prev
from research import enroll_stream_votes as corpus
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import read, write, sha

PUBLIC = corpus.PUBLIC
PRIVATE = corpus.HERE
REG = PUBLIC / "jobs.json"
FIXED = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
CODE = (*prev.CODES, "research/train_stream_votes.py", "radial/stream_interval_votes.py")
setup = prev.setup
prepare = prev.prepare
plan = prev.plan
earlier = prev.earlier


def objective(model, page, bank, labels, pairs, arm):
    scores, extra = model.supervise(page, bank, labels, arm)
    endpoint, signals = prev.objective(scores, labels, pairs, True)
    return endpoint + extra.mean(), torch.cat(
        (signals, torch.stack((extra.detach().double().sum(), extra.detach().double().mean())))
    )


def update(arm, model, opt, sources, i, cuda=True):
    order, english, chinese = sources
    group, n, _, new = order[i - 1]
    pairs = group != "en"
    table = chinese if pairs else english
    batch = prev.interleave(new) if pairs else new
    page, labels = table.get(n, batch)

    def forward(part):
        assert part == 0
        return objective(model, page, table.bank, labels, pairs, arm)

    return prev.lesson.update(model, opt, "find", i, len(order), forward, cuda=cuda)


def measured(acc, steps):
    base = prev.measured(torch.cat((acc[:-3], acc[-1:])), steps)
    extra, average = acc[-3:-1].tolist()
    return base | dict(
        interior_per_request=extra / base["questions"],
        combined_per_step=base["mean_loss"] + average / steps,
    )


def manifest(compiled):
    if not __debug__ or sha(prev.REG) != FIXED or sha(PUBLIC / "protocol.md") != corpus.PLAN:
        raise ValueError("Changed paired reader or registered comparison")
    previous = prev.manifest(compiled)
    assert read(prev.REG) == previous
    with torch.random.fork_rng(devices=[]):
        net = Votes(Selector("shift"))
    total = sum(p.numel() for p in net.parameters())
    assert total == 394211 and total - previous["parameters"] == 12545 and W == 96
    return dict(
        plan=corpus.PLAN,
        paired=FIXED,
        compiled=compiled,
        earlier=previous["earlier"],
        total=previous["total"],
        arms=list(ARMS),
        rate=prev.RATE,
        seed=plan.SEED,
        endpoint=previous["parameters"],
        parameters=total,
        projection=earlier.signature(net.vote),
        extra_seed=SEED,
        coefficient=0.5,
        auxiliary=1,
        agreement=2,
        code={k: sha(k) for k in CODE},
    )


def register(pin):
    if REG.exists() or pin != FIXED:
        raise ValueError("Require unchanged comparison")
    corpus.cpu()
    record = manifest(read(prev.REG)["compiled"])
    write(REG, record)
    print("registered", sha(REG), record["parameters"])


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown condition")
    return PUBLIC / f"{arm}.json", PRIVATE / arm


def guard(start, limit=3600):
    cost = earlier.guard(start)
    if (
        cost["wall_seconds"] >= limit
        or cost["cgroup_peak"] > 14 * 2**30
        or cost["allocated"] >= 18 * 2**30
    ):
        raise RuntimeError("Resource limit exceeded")
    return cost


def fit(pin, startpin, arm):
    start = perf_counter()
    target, root = paths(arm)
    if not __debug__ or target.exists() or not pin or sha(REG) != pin:
        raise ValueError("Need published registration, one fit per condition")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = energy(owner.gpus)
        meta = read(REG)
        assert meta == manifest(meta["compiled"])
        evidence = earlier.document("find", "shift", startpin, meta["earlier"], sha(earlier.ADMISSION))
        parent = Reader.load("shift", startpin, device=owner.device).layer
        initial = earlier.signature(parent)
        assert initial == evidence["final"]
        assert parent.dimensions()["total"] == meta["endpoint"]
        net = Votes(parent)
        assert sum(p.numel() for p in net.parameters()) == meta["parameters"]
        assert earlier.signature(net.vote) == meta["projection"]
        origin = earlier.signature(net)
        opt = setup(net, owner.device)
        tags = dict(
            registration=pin,
            ancestor=startpin,
            arm=arm,
            initial=initial,
            origin=origin,
            projection=meta["projection"],
            parameters=meta["parameters"],
            torch=str(torch.__version__),
            total=meta["total"]["steps"],
        )
        sources = prepare(read(plan.REPORT), owner.device)
        if root.exists():
            state = earlier.resume(root, net, opt, tags)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, history=[], runs=[])
        before = i = state["step"]
        session = dict(start=i, invocation=os.environ["INVOCATION_ID"], energy=entry)
        state["runs"].append(session)
        torch.cuda.synchronize()
        begin = since = perf_counter()
        acc = None
        for i in range(before + 1, tags["total"] + 1):
            val = update(arm, net, opt, sources, i)
            acc = val if acc is None else acc + val
            if i % 128 and i != tags["total"]:
                continue
            summary = measured(acc, i - before)
            moment = perf_counter()
            now = guard(start)
            session.update(step=i, seconds=moment - begin, resources=now)
            row = dict(begin=before, step=i, seconds=moment - since, **summary)
            state["history"].append(row)
            state["step"] = i
            print(
                arm,
                i,
                round(summary["nll"], 5),
                round(summary["exact"], 5),
                round(moment - since, 3),
                now["allocated"],
                flush=True,
            )
            if not i % 1024 or i == tags["total"]:
                earlier.save(root, net, opt, state)
            write(root / "progress.json", dict(step=i, record=row, job=tags))
            acc = None
            since = moment
            before = i
        terminal = read(root / "cursor.json")
        history = state["history"]
        assert history[0]["begin"] == 0 and i == terminal["step"] == tags["total"] == history[-1]["step"]
        assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
        assert sum(x["questions"] for x in history) == meta["total"]["presentations"]
        assert 2 * sum(x["pairs"] for x in history) == meta["total"]["new"] + meta["total"]["cmrc"]
        learned = earlier.signature(net)
        assert learned == terminal["tensors"] != origin
        assert (
            earlier.signature(net.vote) != meta["projection"]
            and earlier.signature(net.reader) != initial
        )
        serving = net.reader if arm == "teach" else net
        final = earlier.signature(serving)
        file = root / "weights.safetensors"
        if not file.exists():
            save_file(earlier.weights(serving), str(file))
        restored = Selector("shift") if arm == "teach" else Votes(Selector("shift"))
        restored.load_state_dict(load_file(str(file)), strict=True)
        assert earlier.signature(restored) == final
        write(root / "history.json", history)
        record = dict(
            **tags,
            steps=i,
            final=final,
            learned=learned,
            served=sum(p.numel() for p in serving.parameters()),
            file=str(file),
            weights=sha(file),
            bytes=file.stat().st_size,
            recovery=sha(root / "cursor.json"),
            checkpoint=terminal["checkpoint"],
            history=history,
            progress=sha(root / "history.json"),
            runs=state["runs"],
            train_seconds=sum(h["seconds"] for h in history),
            last_energy=energy(owner.gpus),
            cost=guard(start),
        )
        write(target, record)
        print("fit", arm, sha(target), record["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
