"""One independently addressed adaptation from the original camera per process."""

from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import load_file, save
from research.ink_span import optics
from . import focus as f, study as s, lines, preflight
from .study import c


FIELDS = (
    "loss",
    "supervised",
    "alignment",
    "key",
    "presence",
    "phase",
    "width",
    "f1",
    "top",
    "natural",
    "independent",
    "phase_hit",
    "masked",
    "geometry",
    "complete",
    "separate",
)


def freeze(name, reader, reference):
    exact = f.samples(reader, reference)
    signature = f.fingerprint(reader)
    path = s.W / (name + ".safetensors")
    payload = save(
        {
            k: v.detach().contiguous().cpu()
            for k, v in sorted(reader.state_dict().items())
        }
    )
    key = c.install(path, lambda fd: fd.write(payload))
    _, replica, _, _ = f.load("cuda")
    replica.load_state_dict(load_file(str(c.check(path, key))))
    assert f.fingerprint(replica) == signature
    returned = f.samples(replica, reference)
    assert torch.equal(returned, exact) and torch.isfinite(exact).all()
    return {path.name: key}, signature, c.digest(returned.numpy().tobytes())


def fit(name, pre, course, arm, seed):
    teacher, learner, bank, stamp = f.load("cuda")
    assert f.fingerprint(teacher) == f.fingerprint(learner) == pre["initial"]
    assert c.digest(bank.cpu().numpy().tobytes()) == pre["bank"]
    assert pre["model"] == stamp and f.counts(learner) == pre["params"]
    first = torch.cuda.get_rng_state()
    material = lines.Library.load(course, "cuda")
    params = [p for p in learner.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0006, fused=True, weight_decay=0.01)
    labels = np.empty((s.STEPS, s.LINES, s.SIZE), dtype="<i2")
    # Keep the physical receipt of each pass, including order, widths,
    # phase, corruption and unperturbed target. The private label array
    # plus the seed and byte digests permit a full sampler replay.
    view = sha256()
    design = sha256()
    learner.train()
    ref = None
    logs = []
    store = []
    torch.cuda.set_rng_state(first)
    torch.cuda.synchronize()
    start = perf_counter()
    for i in range(s.STEPS):
        x = lines.sample(material)
        if i == 0:
            ref = x
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = optics.rate(i, s.STEPS, 0.0006)
        loss, val = f.objective(learner, teacher, bank, x, arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 3.0)
        optimizer.step()
        store.append(torch.cat((val, norm.detach().view(1))))
        # Authenticate the actual stochastic views, not just their seeds.
        labels[i] = x["label"].cpu().numpy()
        view.update(memoryview(x["gray"].cpu().numpy()))
        for attr in ("face", "site", "shift", "width", "erased", "clean"):
            design.update(memoryview(x[attr].byte().cpu().numpy()))
        if i == 0 or (i + 1) % 512 == 0:
            batch = torch.stack(store).cpu()
            assert torch.isfinite(batch).all() and batch[:, 14:16].eq(1).all()
            stat = dict(zip((*FIELDS, "norm"), batch.mean(0).tolist(), strict=True))
            span = perf_counter() - start
            logs.append(
                dict(
                    step=i + 1,
                    elapsed=span,
                    mean=stat,
                    max_norm=float(batch[:, -1].max()),
                )
            )
            print(
                arm,
                seed,
                i + 1,
                round(span, 1),
                round(stat["f1"], 4),
                round(stat["natural"], 4),
                round(stat["independent"], 4),
                round(stat["alignment"], 5),
                flush=True,
            )
            store.clear()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert all(torch.isfinite(p).all() for p in learner.parameters())
    assert (
        torch.equal(teacher.basis, learner.basis)
        and f.fingerprint(teacher) == pre["initial"]
    )
    files, weights, probe = freeze(name, learner, ref)
    key = f"order-{seed}.npy"
    path = s.W / key
    if arm == "labels":
        files[key] = c.install(path, lambda fd: np.save(fd, labels, allow_pickle=False))
    else:
        files[key] = c.sha(path)
    assert np.array_equal(labels, np.load(path, allow_pickle=False))
    return dict(
        arm=arm,
        seed=seed,
        steps=s.STEPS,
        lines=s.LINES * s.STEPS,
        marks=int(labels.size),
        seconds=elapsed,
        history=logs,
        files=files,
        initial=pre["initial"],
        views=view.hexdigest(),
        layout=design.hexdigest(),
        order=c.digest(labels.tobytes()),
        params=pre["params"],
        trained=weights,
        restored=probe,
    )


def main(pin, name, *reference):
    assert name in s.TRAINED
    arm = name[:-1]
    seed = s.SEEDS[int(name[-1]) - 1]
    a = "labels" + name[-1]
    extra = [] if arm == "labels" else [s.path(a)]
    tick, b = s.begin(
        name,
        s.R / "train.py",
        s.path("preflight"),
        *preflight.SUPPORT,
        *extra,
        gpu=True,
    )
    pre = s.read("preflight", pin)
    assert pre["reset"] and pre["steps"] == s.STEPS
    course = s.read("course", pre["course"])
    original = None
    if arm != "labels":
        original = s.read(a, reference[0])
        assert original["preflight"] == pin and original["seed"] == seed
        s.asset(original, "order-" + str(seed) + ".npy")
    f.setup(seed)
    first = s.old.energy()
    details = fit(name, pre, course, arm, seed)
    board = s.board(first)
    if original is not None:
        for key in (
            "initial",
            "steps",
            "lines",
            "marks",
            "views",
            "layout",
            "order",
            "params",
        ):
            assert original[key] == details[key], key
    s.publish(
        name, tick, b, preflight=pin, comparison=list(reference), board=board, **details
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
