"""One final fit per process. Capture every training row and test the restore."""

from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
from safetensors.torch import save, load_file
import torch
from research.ink_span import optics
from research.reading_refocus import focus as f
from . import course, loss, preflight, study as s
from .study import c

VERIFY = (
    "initial",
    "seed",
    "order",
    "permutation",
    "marks",
    "real",
    "other",
    "steps",
    "batch",
    "views",
    "layout",
    "params",
)
WINDOW = 512


def freeze(name, model, batch):
    reference = f.samples(model, batch)
    signature = f.fingerprint(model)
    path = s.W / f"{name}.safetensors"
    payload = save(
        {
            k: v.detach().contiguous().cpu()
            for k, v in sorted(model.state_dict().items())
        }
    )
    key = c.install(path, lambda fd: fd.write(payload))
    _, other, _, _ = f.load("cuda")
    other.load_state_dict(load_file(str(c.check(path, key))))
    assert f.fingerprint(other) == signature
    restored = f.samples(other, batch)
    assert torch.equal(restored, reference) and torch.isfinite(reference).all()
    return {path.name: key}, signature, c.digest(restored.numpy().tobytes())


def summarize(records, step, start):
    row = torch.stack(records).cpu()
    assert torch.isfinite(row).all()
    assert (row[:, -3] == 1).all() and (row[:, -2] == 0).all()
    assert row[:, -4].max() <= optics.WIDTH
    fields = dict(
        zip((*loss.STATS, "norm"), row.double().mean(0).tolist(), strict=True)
    )
    return dict(
        step=step,
        elapsed=perf_counter() - start,
        batches=len(records),
        real=int(row[:, 12].sum()),
        mean=fields,
        max_norm=float(row[:, -1].max()),
        max_edge=int(row[:, -4].max()),
    )


def fit(pre, name, arm, seed):
    teacher, learner, directions, stamp = f.load("cuda")
    assert pre["model"] == stamp and pre["params"] == f.counts(learner)
    assert pre["initial"] == f.fingerprint(teacher) == f.fingerprint(learner)
    assert c.digest(directions.cpu().numpy().tobytes()) == pre["directions"]
    library = course.Library(s.read("charts", pre["charts"]), seed)
    params = [p for p in learner.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0006, weight_decay=0.01, fused=True)
    learner.train()
    torch.manual_seed(seed)
    labels = np.empty((s.STEPS, s.BATCH, s.SIZE), dtype="<i2")
    views = sha256()
    layout = sha256()
    history = []
    store = []
    torch.cuda.synchronize()
    start = perf_counter()
    for i in range(s.STEPS):
        batch = library.batch(i)
        if i == 0:
            first = batch
            if seed == s.SEEDS[0]:
                assert library.permutation == pre["order"]
                assert c.digest(first["gray"].cpu().numpy().tobytes()) == pre["pixels"]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = optics.rate(i, s.STEPS, 0.0006)
        value, data = loss.objective(learner, batch, arm)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        store.append(torch.cat([data, norm.detach().view(1)]))
        labels[i] = batch["label"].cpu().numpy()
        views.update(memoryview(batch["gray"].cpu().numpy()))
        geom = torch.cat(
            [
                batch[k].reshape(s.BATCH, -1).byte()
                for k in ("site", "shift", "width", "formation", "face", "erased")
            ],
            1,
        )
        layout.update(memoryview(geom.cpu().numpy()))
        if i == 0 or (i + 1) % WINDOW == 0 or i + 1 == s.STEPS:
            log = summarize(store, i + 1, start)
            avg = log["mean"]
            print(
                name,
                i + 1,
                round(log["elapsed"], 2),
                *(
                    round(avg[k], 4)
                    for k in (
                        "loss",
                        "count_mae",
                        "whole_count",
                        "top1",
                        "top1_true_lines",
                    )
                ),
                flush=True,
            )
            history.append(log)
            store.clear()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert (
        sum(x["batches"] for x in history) == s.STEPS
        and sum(x["real"] for x in history) == library.real
    )
    assert all(torch.isfinite(p).all() for p in learner.parameters())
    assert torch.equal(learner.basis, teacher.basis)
    assert f.fingerprint(teacher) == pre["initial"] != f.fingerprint(learner)
    files, trained, probe = freeze(name, learner, first)
    order = s.W / ("labels-" + str(seed) + ".npy")
    if arm == "point":
        files[order.name] = c.install(
            order, lambda fd: np.save(fd, labels, allow_pickle=False)
        )
    else:
        files[order.name] = c.sha(order)
    assert np.array_equal(labels, np.load(order, allow_pickle=False))
    return dict(
        seed=seed,
        arm=arm,
        steps=s.STEPS,
        batch=s.BATCH,
        real=library.real,
        other=len(library.indices.flatten()) - library.real,
        marks=int(labels.size),
        params=pre["params"],
        initial=pre["initial"],
        seconds=elapsed,
        files=files,
        trained=trained,
        restored=probe,
        permutation=library.permutation,
        order=c.digest(labels.tobytes()),
        history=history,
        views=views.hexdigest(),
        layout=layout.hexdigest(),
    )


def main(pin, name, *reference):
    assert name in s.RUNS
    arm = name[:-1]
    seed = s.SEEDS[int(name[-1]) - 1]
    control = "point" + name[-1]
    assert len(reference) == int(arm != "point")
    extra = [s.path(control)] if reference else []
    tick, b = s.begin(
        name,
        *preflight.SUPPORT,
        s.R / "train.py",
        s.path("preflight"),
        *extra,
        gpu=True,
    )
    pre = s.read("preflight", pin)
    assert pre["reset"] and pre["steps"] == s.STEPS and pre["batch"] == s.BATCH
    if reference:
        original = s.read(control, reference[0])
        assert original["preflight"] == pin and original["arm"] == "point"
        s.asset(original, "labels-" + str(seed) + ".npy")
    f.setup(seed)
    first = s.old.old.energy()
    data = fit(pre, name, arm, seed)
    board = s.old.board(first)
    if reference:
        for k in VERIFY:
            assert original[k] == data[k], k
    s.finish(
        name, tick, b, preflight=pin, comparison=list(reference), board=board, **data
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
