"""Check the causal boundary, then cache photographed states and typed endpoints."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
from safetensors.torch import save_file

from equisymbol.visual_dialogue import network, prompt
from research.visual_dialogue import capture, fit as previous, learn as audit
from . import project as p, learn
from .project import C, E, c, blocks, device

BASE = "7d3e3d8896e8733bbf9c84b6cf7d4d50cc328f3c2e1061b239418fad18bdbc2e"
PREFIX = "87552482e31752b45a248d846baa9a615e198e388ce4ab516ae863a1c0939919"
DIRECT = "57c4fcde032de048ecbfa3803b97d56dfd3f6e02568c8076fac8b49c9b0716bf"
OLD_INPUTS = "c271ac5722725d95bea8982d24ac6a5091012b33e7816167766c56bc01184ea3"
BANK = p.CACHE / "prefix"
POINTS = "targets.safetensors"
CODE = (
    C / "freeze.py",
    C / "learn.py",
    C / "project.py",
    c.M / "second_look.py",
    c.R / "fit.py",
    c.R / "capture.py",
    "research/parallel_reading/loss.py",
    "research/parallel_reading/cases.py",
    *device.DEVICE_CODE,
)


def sources(pin):
    parent = previous.check_arm("predict", BASE, PREFIX)
    refs = {
        **parent["bindings"],
        **p.meta(pin)["bindings"],
        str(c.E / "predict.json"): BASE,
        str(c.E / "prefix.json"): PREFIX,
        str(E / "projection.json"): pin,
        **c.pins(CODE),
    }
    c.verify(refs)
    return refs, parent


def base(trunk, record):
    assert record["gpu"]["base"]["sha256"]
    delta = capture.activate(trunk, "predict", dict(predict=record))
    assert audit.digest(delta.state_dict()) == record["terminal"]
    return delta


def ask(trunk, cache, g):
    rows = [cache.turns[i] for i in g]
    labels = [r["y"] for r in rows]
    inputs, starts, _ = prompt.batch(
        trunk,
        [cache.prompt(r["student"]) for r in rows],
        device=trunk.device,
        completion=labels,
        pad_to=8,
    )
    return inputs, starts, labels


@torch.no_grad()
def states(trunk, cache, g):
    inputs, starts, y = ask(trunk, cache, g)
    x = network.encode(trunk, inputs)
    last = x[torch.arange(len(g), device=x.device), [i - 1 for i in starts]]
    return x, inputs["position_ids"], last, starts, y


@torch.no_grad()
def anchor(trunk, cache, g):
    rows = [cache.turns[i] for i in g]
    prompts = [cache.prompt(r["teacher"]) for r in rows]
    assert all(not t.planes for t in prompts)
    typed, n, _ = prompt.batch(trunk, prompts, device=trunk.device)
    idx = torch.tensor([r["anchors"] for r in rows], device=trunk.device)
    assert idx.shape == (len(g), 8) and all(
        max(r["anchors"]) < length for r, length in zip(rows, n, strict=True)
    )
    hidden = network.encode(trunk, typed)
    return hidden[torch.arange(len(g), device=hidden.device)[:, None], idx]


def complete(trunk, cache, g):
    x, pos, _, starts, y = states(trunk, cache, g)
    return x, pos, anchor(trunk, cache, g), starts, y


def recover(fd, trunk, turns, targets, i, j, group):
    x, pos, last, starts, labels = blocks.fetch(
        fd, turns, i, j, group, trunk.device, 2048
    )
    if not torch.equal(
        last, x[torch.arange(len(starts), device=x.device), [i - 1 for i in starts]]
    ):
        raise ArithmeticError("Boundary state changed after a cache round trip")
    return x, pos, targets[group].to(x.device), starts, labels


@torch.no_grad()
def check(trunk, delta, model, cache, g, zero):
    inputs, starts, labels = ask(trunk, cache, g)
    x = network.encode(trunk, inputs)
    earlier, z, mask = model.reader(x, starts)
    assert torch.equal(earlier[~mask], x[~mask])
    changed = int(torch.count_nonzero(earlier != x))
    if zero:
        assert not changed
    else:
        assert changed > 0
    idx = torch.arange(len(starts), device=x.device)
    with delta.apply_to(trunk):
        result = network.complete(trunk, earlier, inputs["position_ids"])
        if zero:
            full = network.full(trunk, inputs).last_hidden_state
            assert torch.equal(full, result)
            assert torch.equal(
                network.projector(trunk, result[idx, [j - 1 for j in starts]]),
                network.projector(trunk, full[idx, [j - 1 for j in starts]]),
            )
    substitutions = 0
    for i, (a, y) in enumerate(zip(starts, labels, strict=True)):
        sub = inputs["input_ids"][i, a : a + len(y) - 1]
        sub.copy_((sub + 31) % prompt.PAD)
        substitutions += len(sub)
    new = network.encode(trunk, inputs)
    later, w, _ = model.reader(new, starts)
    assert (
        substitutions > 0
        and torch.equal(x[mask], new[mask])
        and torch.equal(earlier[mask], later[mask])
        and torch.equal(z, w)
    )
    with delta.apply_to(trunk):
        altered = network.complete(trunk, later, inputs["position_ids"])
        assert torch.equal(result[mask], altered[mask])
    return dict(
        initial=zero,
        n=len(g),
        replaced=substitutions,
        changed=changed,
        leaks=0,
        outside=0,
        before_write=c.digest(
            earlier[mask].contiguous().cpu().view(torch.uint8).numpy().tobytes()
        ),
    )


def exercise(trunk, record, cache):
    delta = base(trunk, record)
    design = cache.meta["order"]["maxima"]
    choices = list(dict.fromkeys([(0, 0), *map(tuple, design.values())]))
    summaries = {}
    for arm in learn.ARMS:
        model, opt = learn.prepare(trunk.device, arm)
        initial = audit.digest(model.reader.state_dict())
        checks = [
            check(trunk, delta, model, cache, cache.schedule[i][j], True)
            for i, j in choices
        ]
        steps = []
        for k, i in enumerate(dict.fromkeys(i for i, j in choices), 1):
            batch = cache.schedule[i]
            vec = torch.cat([anchor(trunk, cache, g) for g in batch])
            mean = vec.float().mean((0, 1))
            stream = (complete(trunk, cache, g) for g in batch)
            steps.append(learn.update(trunk, delta, model, opt, stream, arm, k, mean))
        checks.extend(
            check(trunk, delta, model, cache, cache.schedule[i][j], False)
            for i, j in choices
        )
        assert not any(
            q.grad is not None or q.requires_grad
            for net in (trunk, delta)
            for q in net.parameters()
        )
        terminal = audit.digest(model.reader.state_dict())
        assert terminal != initial
        summaries[arm] = dict(
            initial=initial, discarded=terminal, checks=checks, steps=steps
        )
    x, y = summaries.values()
    assert x["initial"] == y["initial"]
    assert x["steps"][0]["main"] == y["steps"][0]["main"]
    assert x["discarded"] != y["discarded"]
    # Check the native storage path independently of the training loop.
    g = cache.schedule[0][0]
    sample = states(trunk, cache, g)
    mem = torch.zeros(len(cache.turns), learn.COUNT, 2048, dtype=torch.bfloat16)
    mem[g] = anchor(trunk, cache, g).cpu()
    tensors = {}
    blocks.add(tensors, 0, 0, g, sample)
    with TemporaryDirectory(dir=p.CACHE) as directory:
        path = Path(directory) / blocks.file(0)
        matching = [[g]]
        rec = blocks.export(path, tensors, 0, matching)
        with blocks.reader(path, rec, 0, matching) as fd:
            batch = recover(fd, trunk, cache.turns, mem, 0, 0, g)
            actual = complete(trunk, cache, g)
            assert (
                all(
                    torch.equal(a, b)
                    for a, b in zip(actual[:3], batch[:3], strict=True)
                )
                and actual[3:] == batch[3:]
            )
    return summaries


def trial(inputs):
    t = c.start()
    path = E / "trial.json"
    if path.exists():
        raise FileExistsError(path)
    refs, parent = sources(inputs)
    gpu = {}
    with p.Cache(inputs) as cache, device.open_reader(gpu) as trunk:
        assert gpu["base"] == parent["gpu"]["base"]
        test = exercise(trunk, parent, cache)
    c.verify(refs)
    print(
        "trial",
        c.save(
            path,
            dict(
                bindings=refs,
                inputs=inputs,
                parent=parent["terminal"],
                gpu=gpu,
                arms=test,
                cost=c.cost(t),
            ),
        ),
        gpu["allocated_peak"],
    )


def prefix(pin):
    t = c.start()
    trial_result = c.read(E / "trial.json", pin)
    inputs = trial_result["inputs"]
    path = E / "prefix.json"
    if path.exists() or BANK.exists():
        raise FileExistsError(path)
    refs, parent = sources(inputs)
    if trial_result["bindings"] != refs or trial_result["parent"] != parent["terminal"]:
        raise ValueError("Preflight used a different base or inputs")
    refs[str(E / "trial.json")] = pin
    gpu = {}
    summary = Counter()
    files = {}
    with TemporaryDirectory(dir=p.CACHE) as folder:
        root = Path(folder) / "encodings"
        root.mkdir()
        with p.Cache(inputs) as cache, device.open_reader(gpu) as trunk:
            assert gpu["base"] == parent["gpu"]["base"]
            schedule = cache.schedule
            targets = torch.empty(len(cache.turns), 8, 2048, dtype=torch.bfloat16)
            visited = Counter()
            for i in range(0, len(schedule), blocks.STRIDE):
                series = schedule[i : i + blocks.STRIDE]
                tensors = {}
                for k, step in enumerate(series, i):
                    for j, g in enumerate(step):
                        batch = states(trunk, cache, g)
                        blocks.add(tensors, k, j, g, batch)
                        targets[g] = anchor(trunk, cache, g).cpu()
                        visited.update(g)
                        summary["actions"] += sum(map(len, batch[-1]))
                        summary["requests"] += len(g)
                        summary["padded"] += len(g) * batch[0].size(1)
                        del batch

                fn = blocks.file(i)
                files[fn] = blocks.export(root / fn, tensors, i, series)
                summary["bytes"] += files[fn]["bytes"]
                del tensors
                if i % 64 == 0:
                    print(
                        "captured",
                        i + len(series),
                        round(c.cost(t)["wall_s"], 1),
                        flush=True,
                    )
            assert visited == Counter(range(len(cache.turns)))
            order = cache.meta["order"]
            assert summary["actions"] == order["responses"] and summary[
                "requests"
            ] == len(cache.turns)
            assert summary["padded"] == order["padded_positions"]
            # Accumulate the hidden-view mean in float64 over all positions and rows.
            center = torch.zeros(2048, dtype=torch.float64)
            for r in targets.split(128):
                center += r.double().sum((0, 1))
            center = (center / (8 * len(cache.turns))).float()
            assert torch.isfinite(center).all()
            save_file(dict(targets=targets, center=center), root / POINTS)
        c.verify(refs)
        for k, record in files.items():
            c.check(root / k, record["sha256"])
        teachers = dict(
            sha256=c.sha(root / POINTS),
            bytes=(root / POINTS).stat().st_size,
            size=list(targets.shape),
            mean_norm=float(center.norm()),
        )
        root.rename(BANK)
    print(
        "cached",
        c.save(
            path,
            dict(
                bindings=refs,
                gpu=gpu,
                trial=pin,
                inputs=inputs,
                files=files,
                counts=summary,
                order=order,
                teachers=teachers,
                cost=c.cost(t),
            ),
        ),
        summary,
        flush=True,
    )


if __name__ == "__main__":
    {"trial": trial, "prefix": prefix}[sys.argv[1]](*sys.argv[2:])
