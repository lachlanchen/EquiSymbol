"""Cache complete four-way groups and answer-free, isolated page vectors."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from research.parallel_reading.freeze import init, PRIOR, BASELINE
import torch

from equisymbol.visual_dialogue import network, prompt
from research.visual_dialogue import (
    blocks,
    common as c,
    device,
    fit as previous,
    learn,
)
from . import project as p, loss
from .download import R as C, E

FOLDER = p.CACHE / "prefix"
CODE = tuple(
    C / f for f in ("loss.py", "freeze.py", "messages.py", "project.py")
) + tuple(c.R / f for f in ("learn.py", "blocks.py", "features.py", "fit.py"))
CODE += ("research/parallel_reading/freeze.py", "research/parallel_reading/loss.py")
STRIDE = blocks.STRIDE


def source(inputs, rehearsal, weights):
    if rehearsal != PRIOR or weights != BASELINE:
        raise ValueError("Unexpected starting reader or replay")
    old = previous.check_arm("predict", weights, rehearsal)
    spec = c.closed("prefix.json", rehearsal)
    assert old["order"] == spec["order"]
    refs = {
        **old["bindings"],
        **p.meta(inputs)["bindings"],
        str(c.E / "prefix.json"): rehearsal,
        str(c.E / "predict.json"): weights,
        str(E / "projection.json"): inputs,
        **c.pins([*CODE, *device.DEVICE_CODE]),
    }
    c.verify(refs)
    return refs, old


@torch.no_grad()
def states(trunk, cache, group):
    if len(group) != 4:
        raise ValueError(
            "A presentation cannot be separated from its other three orders"
        )
    records = [cache.turns[i] for i in group]
    h = [r["teacher"]["ink"] for r in records]
    if h[0] != h[3] or h[1] != h[2] or h[0] == h[1]:
        raise ValueError("Incomplete contrast")
    prompts = [cache.prompt(t["teacher"]) for t in records[:2]]
    z = network.targets(trunk, prompts)
    teacher = z[[0, 1, 1, 0]]
    assert bool((z[0] != z[1]).any())
    y = [t["y"] for t in records]
    inputs, starts, _ = prompt.batch(
        trunk,
        [cache.prompt(t["student"]) for t in records],
        device=trunk.device,
        completion=y,
        pad_to=8,
    )
    x = network.encode(trunk, inputs)
    return x, inputs["position_ids"], teacher, starts, y


def stream(fd, trunk, cache, step):
    for j, group in enumerate(cache.schedule[step]):
        yield blocks.fetch(fd, cache.turns, step, j, group, trunk.device, 2048)


@torch.no_grad()
def equivalence(trunk, delta, cache, group):
    x, pos, teacher, starts, labels = states(trunk, cache, group)
    inputs, check, _ = prompt.batch(
        trunk,
        [cache.prompt(cache.turns[i]["student"]) for i in group],
        device=trunk.device,
        completion=labels,
        pad_to=8,
    )
    assert starts == check and torch.equal(inputs["position_ids"], pos)
    with delta.apply_to(trunk):
        full = network.full(trunk, inputs).last_hidden_state
        sliced = network.complete(trunk, x, pos)
        diff = (full - sliced).abs().max().item()
        value, decisions = loss.values(trunk, sliced, starts, labels, teacher, True)
        original = learn.costs(
            trunk, sliced, starts, labels, torch.zeros_like(sliced[:, 0])
        )[0]
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value[0], original)
        if diff:
            raise ArithmeticError("Sliced model changed the full computation")
        changed = 0
        for i, (start, target) in enumerate(zip(starts, labels, strict=True)):
            window = inputs["input_ids"][i, start : start + len(target) - 1]
            window.copy_((window + 23) % prompt.PAD)
            changed += len(window)
        alternate = network.full(trunk, inputs).last_hidden_state
        leak = max(
            (a[:start] - b[:start]).abs().max().item()
            for a, b, start in zip(full, alternate, starts, strict=True)
        )
        assert changed and leak == 0
        return dict(
            split_max=diff,
            prompt_change=leak,
            changed=changed,
            requests=len(group),
            original_ce_gap=abs(float(value[0] - original)),
            interaction=float(value[1] / len(group)),
            decisions=decisions,
        )


def exercise(trunk, cache, prior):
    delta, opt = init(trunk, prior)
    cases = list(
        dict.fromkeys(
            [tuple(pair) for pair in [[0, 0], *cache.meta["order"]["maxima"].values()]]
        )
    )
    checks = [
        dict(step=i, micro=j, **equivalence(trunk, delta, cache, cache.schedule[i][j]))
        for i, j in cases
    ]
    with TemporaryDirectory(dir=p.CACHE) as tmp:
        first = cache.schedule[:1]
        tensors = {}
        path = Path(tmp) / blocks.file(0)
        for j, group in enumerate(first[0]):
            blocks.add(tensors, 0, j, group, states(trunk, cache, group))
        record = blocks.export(path, tensors, 0, first)
        with blocks.reader(path, record, 0, first) as handle:
            for group, stored in zip(
                first[0], stream(handle, trunk, cache, 0), strict=True
            ):
                direct = states(trunk, cache, group)
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(direct[:3], stored[:3], strict=True)
                )
                assert direct[3:] == stored[3:]
    metrics = []
    for i in dict.fromkeys(k[0] for k in cases):
        micro = [states(trunk, cache, group) for group in cache.schedule[i]]
        metrics.append(
            loss.update(
                trunk,
                delta,
                opt,
                micro,
                "fork",
                new=True,
                step=len(metrics) + 1,
                count=2048,
            )
        )
    assert learn.digest(delta.state_dict()) != prior["terminal"]
    assert not any(q.requires_grad or q.grad is not None for q in trunk.parameters())
    assert not delta.in_use
    # No optimizer state or update leaves this function.
    return dict(checks=checks, discarded=metrics)


def trial(inputs, rehearsal, weights):
    tick = c.start()
    path = E / "trial.json"
    if path.exists():
        raise FileExistsError(path)
    refs, prior = source(inputs, rehearsal, weights)
    gpu = {}
    with p.Cache(inputs) as cache, device.open_reader(gpu) as trunk:
        report = exercise(trunk, cache, prior)
        assert gpu["base"] == prior["gpu"]["base"]
    assert gpu["allocated_peak"] <= 19 << 30
    c.verify(refs)
    print(
        "preflight",
        c.save(
            path,
            dict(
                bindings=refs,
                gpu=gpu,
                inputs=inputs,
                rehearsal=rehearsal,
                weights=weights,
                identity=prior["terminal"],
                test=report,
                cost=c.cost(tick),
            ),
        ),
        gpu["allocated_peak"],
        len(report["checks"]),
        flush=True,
    )


def prefix(pin):
    tick = c.start()
    path = E / "prefix.json"
    if path.exists() or FOLDER.exists():
        raise FileExistsError(FOLDER)
    pre = c.read(E / "trial.json", pin)
    refs, prior = source(pre["inputs"], pre["rehearsal"], pre["weights"])
    if pre["bindings"] != refs or prior["terminal"] != pre["identity"]:
        raise ValueError("The discarded preflight used a different reader")
    refs[str(E / "trial.json")] = pin
    gpu, files = {}, {}
    counts = Counter()
    with TemporaryDirectory(dir=p.CACHE) as temporary:
        root = Path(temporary) / "blocks"
        root.mkdir()
        with p.Cache(pre["inputs"]) as cache, device.open_reader(gpu) as trunk:
            schedule = cache.schedule
            for i in range(0, len(schedule), STRIDE):
                series = schedule[i : i + STRIDE]
                tensors = {}
                for step, batch in enumerate(series, i):
                    for j, group in enumerate(batch):
                        sample = states(trunk, cache, group)
                        blocks.add(tensors, step, j, group, sample)
                        x = sample[0]
                        counts["positions"] += x.size(0) * x.size(1)
                        counts["decisions"] += sum(map(len, sample[-1]))
                        counts["requests"] += len(group)
                        counts["isolated"] += 2
                        del x, sample
                fname = blocks.file(i)
                files[fname] = blocks.export(root / fname, tensors, i, series)
                counts["bytes"] += files[fname]["bytes"]
                del tensors
                if i % 64 == 0:
                    print("captured", i, count_time(tick), flush=True)
            assert gpu["base"] == prior["gpu"]["base"]
            order = cache.meta["order"]
            assert counts["decisions"] == order["responses"]
            assert counts["positions"] == order["padded_positions"]
            assert counts["requests"] == len(schedule) * learn.EFFECTIVE
        c.verify(refs)
        for name, meta in files.items():
            c.check(root / name, meta["sha256"])
        root.rename(FOLDER)
    report = dict(
        bindings=refs,
        files=files,
        gpu=gpu,
        trial=pin,
        inputs=pre["inputs"],
        order=order,
        counts=counts,
        cost=c.cost(tick),
    )
    print("frozen", c.save(path, report), counts, flush=True)


def count_time(tick):
    return round(c.cost(tick)["wall_s"], 3)


if __name__ == "__main__":
    {"trial": trial, "prefix": prefix}[sys.argv[1]](*sys.argv[2:])
