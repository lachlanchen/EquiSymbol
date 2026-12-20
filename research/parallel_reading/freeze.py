"""Check the exact adaptation boundary, then capture each new training state once."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from safetensors.torch import load_file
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
from .sources import C, E

FOLDER = p.CACHE / "prefix"
PRIOR = "87552482e31752b45a248d846baa9a615e198e388ce4ab516ae863a1c0939919"
BASELINE = "7d3e3d8896e8733bbf9c84b6cf7d4d50cc328f3c2e1061b239418fad18bdbc2e"
CODE = tuple(C / f for f in ("loss.py", "freeze.py", "cases.py", "project.py")) + tuple(
    c.R / f for f in ("learn.py", "blocks.py", "features.py", "fit.py")
)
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


def init(trunk, metadata):
    delta, opt = learn.initialization(trunk)
    path = previous.files("predict")[2]
    weights = load_file(c.check(path, metadata["weights"]))
    delta.load_state_dict(weights, strict=True)
    assert learn.digest(delta.state_dict()) == metadata["terminal"]
    assert (
        sum(p.numel() for p in delta.parameters()) == metadata["parameters"] == 6225920
    )
    return delta, opt


def states(trunk, cache, group):
    sample = [cache.turns[i] for i in group]
    y = [r["y"] for r in sample]
    args, starts, _ = prompt.batch(
        trunk,
        [cache.prompt(r["student"]) for r in sample],
        device=trunk.device,
        completion=y,
        pad_to=8,
    )
    x = network.encode(trunk, args)
    # The existing storage format includes a per-prompt vector. Keep the
    # actual end-of-prompt state for a readback check. Neither loss uses it.
    snapshot = x[torch.arange(len(group), device=x.device), [i - 1 for i in starts]]
    return x, args["position_ids"], snapshot, starts, y


def stream(fd, trunk, cache, step):
    for j, group in enumerate(cache.schedule[step]):
        item = blocks.fetch(fd, cache.turns, step, j, group, trunk.device, 2048)
        x, _, last, starts, _ = item
        assert torch.equal(
            last, x[torch.arange(len(starts), device=x.device), [i - 1 for i in starts]]
        )
        yield item


@torch.no_grad()
def equivalence(trunk, delta, cache, group):
    x, pos, _, starts, labels = states(trunk, cache, group)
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
        y = loss.action_losses(trunk, sliced, starts, labels)
        original = learn.costs(
            trunk, sliced, starts, labels, torch.zeros_like(sliced[:, 0])
        )[0]
        value = loss.measurements(y, labels, True)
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
            decisions=len(y),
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
        micro = (states(trunk, cache, group) for group in cache.schedule[i])
        metrics.append(
            loss.update(
                trunk,
                delta,
                opt,
                micro,
                "fork",
                new=True,
                step=len(metrics) + 1,
                count=1536,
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
