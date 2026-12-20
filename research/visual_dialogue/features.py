"""Measure the frozen prompt and answer prefix once for both comparisons."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import torch

from equisymbol.visual_dialogue import prompt, network as n
from . import common as c, learn, prepare, blocks, device

STEPS = learn.STEPS // learn.PARTS
CACHE = prepare.CACHE / "prefixes"
CODE = (c.R / "features.py", c.R / "blocks.py", learn.CODE, c.R / "prepare.py")


def root(part):
    if part not in range(learn.PARTS):
        raise ValueError("Unknown activation block")
    return CACHE / str(part)


def report(part):
    return f"prefix/{part}.json"


def binding(method, planes):
    return {**device.bind(method), **c.pins(CODE), str(c.E / "planes-fit.json"): planes}


def order(rows):
    seq = learn.plan(rows)
    counts = learn.summary(rows, seq)
    assert len(seq) == learn.STEPS and counts["responses"] == 589192
    return seq, counts


@torch.no_grad()
def equivalence(trunk, delta, cache, group, state, *, depth=n.BLOCKS):
    x, pos, _, lengths, y = state
    calls = [cache.prompt(cache.turns[i]["student"]) for i in group]
    args, q, _ = prompt.batch(trunk, calls, device=trunk.device, completion=y, pad_to=8)
    assert q == lengths and torch.equal(args["position_ids"], pos)
    full = n.full(trunk, args).last_hidden_state
    with delta.apply_to(trunk):
        sliced = n.complete(trunk, x, pos, blocks=depth)
    dif = (full - sliced).abs().amax().item()
    if dif != 0:
        raise ArithmeticError(f"Split disagrees with frozen full computation: {dif}")
    ids = args["input_ids"]
    changed = 0
    for i, (end, answer) in enumerate(zip(q, y, strict=True)):
        target = ids[i, end : end + len(answer) - 1]
        changed += target.numel()
        target.copy_((target + 17) % prompt.PAD)
    alternate = n.full(trunk, args).last_hidden_state
    assert changed > 0
    leak = max(
        (full[i, :k] - alternate[i, :k]).abs().amax().item() for i, k in enumerate(q)
    )
    if leak:
        raise ArithmeticError("A later answer changes the prompt state")
    return dict(
        split_max=dif,
        changed=changed,
        leak=leak,
        positions=full.numel() // full.shape[-1],
    )


def trial(trunk, cache, seq, count):
    delta, op = learn.initialization(trunk)
    start = learn.digest(delta.state_dict())
    num = sum(p.numel() for p in delta.parameters())
    assert delta.begin == 18 and num == 6225920
    used = set()
    parities = []
    chosen = [(0, 0), *map(tuple, count["maxima"].values())]
    for t, j in chosen:
        if (t, j) in used:
            continue
        group = seq[t][j]
        z = learn.freeze(trunk, cache, group)
        check = equivalence(trunk, delta, cache, group, z)
        parities.append(dict(t=t, j=j, **check))
        used.add((t, j))
        del z
    # Archive a complete update and reload it through the production path.
    with TemporaryDirectory(dir=prepare.CACHE) as tmp:
        dest = Path(tmp) / blocks.file(0)
        data = {}
        for j, group in enumerate(seq[0]):
            blocks.add(data, 0, j, group, learn.freeze(trunk, cache, group))
        record = blocks.export(dest, data, 0, seq[:1])
        del data
        with blocks.reader(dest, record, 0, seq[:1]) as reader:
            for j, group in enumerate(seq[0]):
                state = learn.freeze(trunk, cache, group)
                stored = blocks.fetch(
                    reader, cache.turns, 0, j, group, trunk.device, 2048
                )
                if not (
                    all(
                        torch.equal(a, b)
                        for a, b in zip(stored[:3], state[:3], strict=True)
                    )
                    and stored[3:] == state[3:]
                ):
                    raise ArithmeticError("Cache round trip changed the input")
            del state, stored
    steps = []
    for t in dict.fromkeys(k for k, _ in chosen):

        def stream(step):
            for group in seq[step]:
                yield learn.freeze(trunk, cache, group)

        result = learn.update(trunk, delta, op, stream(t), "predict", len(steps) + 1)
        if not result["norm"] > 0:
            raise ArithmeticError("No training signal")
        steps.append(dict(batch=t, **result))
        print("trial", steps[-1], flush=True)
    trained = learn.digest(delta.state_dict())
    assert start != trained and all(
        v["exp_avg"].dtype == torch.float32 for v in op.state.values()
    )
    check, _ = learn.initialization(trunk)
    assert learn.digest(check.state_dict()) == start
    # One combined test of the trained branch, token feedback and picture readback.
    ids = list(seq[0][0][:2])
    requests = [cache.prompt(cache.turns[i]["student"]) for i in ids]
    path = []
    responses = n.generate(
        trunk,
        requests,
        delta,
        limit=32,
        before_feedback=lambda i, t, s: path.append((i, t, s)),
    )
    assert len(path) == sum(len(a.feedback) for a in responses)
    test = []
    for i, a in enumerate(responses):
        assert [s for k, t, s in path if i == k] == list(a.decisions)
        test.append(
            {
                "row": ids[i],
                "record": c.digest(c.orjson.dumps(a.record())),
                "steps": len(a.feedback),
                "glyphs": len(a.raw),
                "stop": a.stop,
            }
        )
    return dict(
        begin=delta.begin,
        parameters=num,
        initial=start,
        discarded=trained,
        parity=parities,
        archive=record,
        discarded_steps=steps,
        free=test,
    )


def preflight(method, planes):
    clock = c.start()
    dest = c.E / "trial.json"
    if dest.exists():
        raise FileExistsError(dest)
    bind = binding(method, planes)
    with prepare.Planes("fit", planes) as cache:
        seq, count = order(cache.turns)
        approx = count["padded_positions"] * (2048 * 2 + 4 * 8) + (2048 * 2) * (
            learn.STEPS * learn.EFFECTIVE
        )
        assert shutil.disk_usage(prepare.CACHE).free > approx + 10 * device.GIB
        gpu = {}
        with device.open_reader(gpu) as trunk:
            result = trial(trunk, cache, seq, count)
    c.verify(bind)
    result.update(
        bindings=bind,
        method=method,
        planes=planes,
        order=count,
        expected_bytes=approx,
        accepted=True,
        cost=c.cost(clock),
        gpu=gpu,
    )
    print("ready", c.save(dest, result), flush=True)


def load_trial(pin):
    r = c.closed("trial.json", pin)
    assert (
        r["accepted"] is True
        and r["order"]["steps"] == learn.STEPS
        and r["parameters"] == 6225920
        and r["initial"] != r["discarded"]
        and r["bindings"] == binding(r["method"], r["planes"])
    )
    return r


def measure(trunk, cache, seq, part, folder):
    files = {}
    counts = Counter()
    begin = part * STEPS
    assert STEPS % blocks.STRIDE == 0
    seconds = {"encode": 0.0, "storage": 0.0}
    for t in range(begin, begin + STEPS, blocks.STRIDE):
        tick = device.tick()
        payload = {}
        steps = seq[t : t + blocks.STRIDE]
        for i, groups in enumerate(steps, t):
            for j, group in enumerate(groups):
                state = learn.freeze(trunk, cache, group)
                blocks.add(payload, i, j, group, state)
                x, _, teacher, q, y = state
                counts.update(
                    requests=len(q),
                    labels=sum(map(len, y)),
                    prompt=sum(q),
                    teacher=sum(len(cache.turns[k]["teacher"]["ids"]) for k in group),
                    positions=x.shape[0] * x.shape[1],
                    groups=1,
                )
                del state, x, teacher, q, y
        useful = device.tick()
        name = blocks.file(t)
        path = folder / name
        record = blocks.export(path, payload, t, steps)
        del payload
        with blocks.reader(path, record, t, steps) as fd:
            for i, groups in enumerate(steps, t):
                for j, group in enumerate(groups):
                    z = blocks.fetch(fd, cache.turns, i, j, group, "cpu", 2048)
                    assert torch.isfinite(z[0]).all() and torch.isfinite(z[2]).all()
                    del z
        files[name] = record
        counts.update(bytes=record["bytes"])
        seconds["encode"] += useful - tick
        seconds["storage"] += time.perf_counter() - useful
        print(
            "prefix",
            part,
            t + blocks.STRIDE,
            counts["positions"],
            counts["labels"],
            round(seconds["encode"], 3),
            round(seconds["storage"], 3),
            flush=True,
        )
    assert counts["requests"] == learn.EFFECTIVE * STEPS
    return dict(
        files=files, counts=counts, seconds=seconds, first=begin, last=begin + STEPS - 1
    )


def prefix(index, trial_pin):
    clock = c.start()
    part = int(index)
    location = root(part)
    target = c.E / report(part)
    if location.exists() or target.exists():
        raise FileExistsError(target)
    spec = load_trial(trial_pin)
    CACHE.mkdir(exist_ok=True, parents=True)
    with prepare.Planes("fit", spec["planes"]) as cache, TemporaryDirectory(
        dir=CACHE
    ) as tmp:
        seq, count = order(cache.turns)
        assert count == spec["order"]
        folder = Path(tmp) / "blocks"
        folder.mkdir()
        gpu = {}
        with device.open_reader(gpu) as trunk:
            result = measure(trunk, cache, seq, part, folder)
        assert gpu["base"] == spec["gpu"]["base"]
        bind = {**spec["bindings"], str(c.E / "trial.json"): trial_pin}
        c.verify(bind)
        folder.rename(location)
    result.update(
        part=part,
        trial=trial_pin,
        bindings=bind,
        order=count["digest"],
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("stored", part, c.save(target, result), flush=True)


def parts(pin, pins):
    trial = load_trial(pin)
    if len(pins) != learn.PARTS:
        raise ValueError("Expected all activation blocks")
    records = []
    summary = Counter()
    for k, h in enumerate(pins):
        rec = c.closed(report(k), h)
        assert (
            rec["trial"] == pin
            and rec["part"] == k
            and rec["order"] == trial["order"]["digest"]
            and rec["first"] == k * STEPS
            and rec["last"] == (k + 1) * STEPS - 1
        )
        assert set(rec["files"]) == {
            blocks.file(i) for i in range(k * STEPS, (k + 1) * STEPS, blocks.STRIDE)
        }
        assert rec["gpu"]["base"] == trial["gpu"]["base"]
        summary.update(rec["counts"])
        records.append(rec)
    assert (
        summary["positions"] == trial["order"]["padded_positions"]
        and summary["requests"] == learn.EFFECTIVE * learn.STEPS
        and summary["labels"] == trial["order"]["responses"]
    )
    return trial, records, dict(summary)


def seal(pin, *pins):
    clock = c.start()
    trial, recs, total = parts(pin, pins)
    bind = {**trial["bindings"], str(c.E / "trial.json"): pin}
    for k, h in enumerate(pins):
        bind[str(c.E / report(k))] = h
        for f, d in recs[k]["files"].items():
            c.check(root(k) / f, d["sha256"])
    print(
        "sealed",
        c.save(
            c.E / "prefix.json",
            dict(
                bindings=bind,
                trial=pin,
                parts=pins,
                counts=total,
                initial=trial["initial"],
                order=trial["order"],
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    {"trial": preflight, "prefix": prefix, "seal": seal}[sys.argv[1]](*sys.argv[2:])
