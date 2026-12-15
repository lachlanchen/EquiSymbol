"""A matched two-accelerator comparison, with a one-device replay path.

Each independent fit gets the entire same schedule, initial tensors and
automatic page stream. No all-reduce is used for gradients.
"""

from __future__ import annotations
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from radial.ilm import point, relation as net, binding, point_learning, paired_learning as learn
from research import ilm_pair_pages as data
from research import train_stream_glance as tools, stream_runtime, train_stream_corpus as corpus
from research.ilm_biography_data import check, resources, read, write, sha

PUBLIC = data.PUBLIC
PRIVATE = data.DIRECTORY
REG = PUBLIC / "jobs.json"


def init():
    torch.manual_seed(data.SEED)
    return net.Relation()


def manifest(pin):
    receipts, records = data.load(pin, "fit")
    layers = init()
    n = sum(q.numel() for q in layers.parameters())
    check(n == 79170, "architecture changed")
    sequence = data.schedule(records)
    check(len(sequence) == receipts["updates"], "updates")
    codefiles = [Path(__file__).resolve()] + [
        Path(m.__file__).resolve()
        for m in (data, net, point, binding, learn, point_learning, tools, stream_runtime, corpus)
    ]
    return dict(
        streams=pin,
        initial=tools.signature(layers),
        model=n,
        rows=receipts["counts"]["fit"],
        epochs=data.EPOCHS,
        seed=data.SEED,
        forms=receipts["config"]["forms"],
        course=data.code(sequence),
        steps=len(sequence),
        modes=list(data.MODES),
        questions=len(sequence) * 4,
        torch=str(torch.__version__),
        numpy=np.__version__,
        code={k.name: sha(k) for k in codefiles},
    )


def guard(start):
    t = perf_counter() - start
    use = resources()
    allocated = torch.cuda.max_memory_allocated()
    check(
        t < 10800
        and allocated < 18 << 30
        and use["max"] <= 20 << 30
        and use["swap.max"] == use["swap.peak"] == 0,
        "resource limit",
    )
    return dict(
        **use,
        wall=t,
        allocated=allocated,
        reserved=torch.cuda.max_memory_reserved(),
        name=torch.cuda.get_device_name(),
    )


def register(pin):
    start = data.optics.begin()
    check(not REG.exists(), "registration already exists")
    cfg = manifest(pin)
    write(REG, cfg)
    print(sha(REG), cfg["steps"], data.optics.cost(start))


def tensors(records, device):
    """One upload per page. The held archive has no labels and cannot pass this check."""
    layer = []
    for entry in records:
        if entry["n"]:
            item, _ = data.stored(entry["page"], entry["file"], training=True)
            check(len(item.labels) == 32 * len(entry["subjects"]), "requests per entry")
            layer.append(item.load(device))
        else:
            layer.append(None)
    return layer


def indices(j, form):
    start = 32 * j + 4 * form
    return list(range(start, start + 4))


def locations(name):
    check(name in data.MODES, "strategy")
    return PUBLIC / (name + ".json"), PRIVATE / name


def document(name, pin):
    card, root = locations(name)
    check(sha(card) == pin, "fit")
    r = read(card)
    check(r["registration"] == sha(REG), "registered run")
    m = read(REG)
    check(
        r["name"] == name
        and r["steps"] == m["steps"]
        and r["initial"] == m["initial"]
        and r["questions"] == m["questions"],
        "complete",
    )
    check(
        sha(root / "weights.safetensors") == r["weights"]
        and sha(root / "cursor.json") == r["cursor"]
        and sha(root / "history.json") == r["history"],
        "terminal digest",
    )
    return r


def summary(acc, steps):
    values = acc.detach().cpu().tolist()
    check(len(values) == 10 and np.isfinite(values).all(), "training values")
    row = dict(updates=steps, nll=values[0] / steps, gradient=values[1] / steps)
    for i, k in enumerate(("present", "absent")):
        a, b, c, d = values[2 + i * 4 : 6 + i * 4]
        row[k] = dict(complete=int(c), pairs=int(d), fields=int(b), hit=int(a))
    check(row["absent"]["pairs"] == 2 * steps, "negative questions")
    return row


def train(pin, *modes):
    wall = perf_counter()
    check(
        pin
        and sha(REG) == pin
        and modes
        and len(set(modes)) == len(modes)
        and not any(locations(k)[0].exists() for k in modes),
        "unseen fit",
    )
    with stream_runtime.job(0.56) as worker:
        check(worker.world == len(modes) and torch.get_num_threads() == 1, "resources")
        name = modes[worker.rank]
        meta = read(REG)
        params = meta["streams"]
        check(meta == manifest(params), "bindings")
        _, records = data.load(params, "fit")
        course = data.schedule(records)
        model = init().to(worker.device)
        check(tools.signature(model) == meta["initial"], "init")
        opt = learn.optimizer(model)
        card, root = locations(name)
        tag = dict(
            registration=pin,
            name=name,
            initial=meta["initial"],
            total=meta["steps"],
            questions=meta["questions"],
        )

        if root.exists():
            state = tools.resume(root, model, opt, tag)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=tag, history=[], step=0, runs=[])
        layers = tensors(records, worker.device)
        lookup = torch.arange(32 * max(len(q["subjects"]) for q in records), device=worker.device).view(
            -1, 8, 4
        )
        worker.barrier()
        torch.cuda.synchronize()
        gpu = [worker.gpus[worker.rank]]
        session = dict(
            start=state["step"],
            invocation=os.environ["INVOCATION_ID"],
            device=gpu[0],
            board_before=corpus.energy(gpu),
        )
        state["runs"].append(session)
        t = perf_counter()
        buffer = None
        for step in range(state["step"] + 1, meta["steps"] + 1):
            k, j, f = course[step - 1]
            lesson = layers[k].take(lookup[j, f])
            v = learn.step(model, opt, lesson, step, len(course), together=name == "grouped")
            buffer = v if buffer is None else buffer + v
            if step % 128 and step < len(course):
                continue
            metric = summary(buffer, step - state["step"])
            history = state["history"]
            history.append(dict(step=step, **metric, seconds=perf_counter() - t))
            state["step"] = step
            usage = guard(wall)
            if not step % 1024 or step == len(course):
                tools.save(root, model, opt, state)
                write(root / "progress.json", history[-1])
            print(
                name,
                step,
                round(metric["nll"], 4),
                metric["present"]["complete"],
                metric["absent"]["complete"],
                round(history[-1]["seconds"], 3),
                usage["allocated"],
                flush=True,
            )
            t = perf_counter()
            buffer = None
        torch.cuda.synchronize()
        session["board_after"] = corpus.energy(gpu)

        c = root / "cursor.json"
        progress = read(c)
        check(
            progress["step"] == meta["steps"] == state["step"]
            and sha(root / progress["file"]) == progress["checkpoint"],
            "checkpoint",
        )
        check(progress["tensors"] == tools.signature(model), "tensors")
        check(sum(b["updates"] for b in state["history"]) == meta["steps"], "learning curve")
        check(meta == manifest(params), "fit changed")
        h = root / "history.json"
        write(h, state["history"])
        w = root / "weights.safetensors"
        save_file(tools.weights(model), str(w))
        restored = init()
        restored.load_state_dict(load_file(str(w)), strict=True)
        check(tools.signature(restored) == progress["tensors"], "restore")
        worker.barrier()
        report = dict(
            **tag,
            steps=state["step"],
            runs=state["runs"],
            weights=sha(w),
            bytes=w.stat().st_size,
            checkpoint=progress["checkpoint"],
            cursor=sha(c),
            history=sha(h),
            initial_loss=state["history"][0],
            last=state["history"][-1],
            train_seconds=sum(r["seconds"] for r in state["history"]),
            cost=guard(wall),
        )
        write(card, report)
        document(name, sha(card))
        print(name, sha(card), report["weights"], report["cost"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    op, *args = sys.argv[1:]
    {"train": train, "register": register}[op](*args)
