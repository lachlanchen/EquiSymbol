"""Training-only prediction of answer representations, with a matched rank-eight writer."""

from __future__ import annotations
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save

from equisymbol.visual_dialogue import network as n
from research.visual_dialogue import (
    blocks,
    common as c,
    learn,
    fit,
    device,
    features,
    prepare,
)
from . import forecast as f

E = c.BASE / "reading-ahead"
W = c.HOME / "reading-ahead"
R = Path("research/reading_ahead")
CODE = (R / "forecast.py", R / "fit.py", fit.CODE)
BANK = W / "targets.safetensors"


def load(name, pin):
    if not pin:
        raise ValueError("Need an external receipt")
    info = c.read(E / (name + ".json"), pin)
    c.verify(info["bindings"])
    return info


def fresh(name):
    path = E / (name + ".json")
    if path.exists():
        raise FileExistsError(path)
    return path


def count(net):
    return sum(t.numel() for t in net.parameters()) if net is not None else 0


def group(fd, turns, i, groups, trunk):
    for j, g in enumerate(groups):
        yield g, blocks.fetch(fd, turns, i, j, g, trunk.device, 2048)


def schedule(cache, source):
    order, stats = features.order(cache.turns)
    if stats != source["order"]:
        raise ValueError("Batch schedule changed")
    return order


def step(trunk, model, opt, fd, cache, t, groups, bank, indices):
    before = [indices[k] for g in groups for k in g]
    stream = group(fd, cache.turns, t, groups, trunk)
    row = model.step(trunk, opt, stream, t + 1, bank, before)
    assert row["labels"] == sum(len(cache.turns[k]["y"]) for g in groups for k in g)
    return row


def block(records, order, t):
    part = t // features.STEPS
    rec = records[part]
    name = blocks.file(t)
    return blocks.reader(
        features.root(part) / name, rec["files"][name], t, order[t : t + blocks.STRIDE]
    )


def preflight(trunk, cache, order, records, bank, indices):
    # All parameters are re-created from the common seed before either fit.
    capture = {}
    with block(records, order, 0) as fd:
        for arm in f.ARMS:
            model = f.Learner(trunk, arm)
            optim = model.optimizer()
            before = learn.digest(model.reader.state_dict())
            initial = learn.digest(model.state_dict())
            assert count(model.reader) == 1556480 and count(model.probe) == (
                524288 if arm == "forecast" else 0
            )
            typ = order[0][0]
            original = blocks.fetch(fd, cache.turns, 0, 0, typ, trunk.device, 2048)
            boundary = features.equivalence(trunk, model.reader, cache, typ, original)
            row = step(
                trunk,
                model,
                optim,
                fd,
                cache,
                0,
                order[0],
                bank if model.probe is not None else None,
                indices,
            )
            after = learn.digest(model.reader.state_dict())
            assert before != after
            # Once the map is no longer at its zero-update initialization,
            # also verify actual post-update predictions on the same request.
            causal = boundary_test(trunk, model, cache, typ)
            capture[arm] = dict(
                initial=initial,
                reader_initial=before,
                discarded=after,
                boundary=boundary,
                causal=causal,
                fit_parameters=count(model),
                step=row,
            )
            del optim, model, original
    a, b = capture.values()
    assert (
        a["reader_initial"] == b["reader_initial"]
        and a["step"]["ce"] == b["step"]["ce"]
    )
    assert a["discarded"] != b["discarded"] and b["step"]["classes"] >= 2
    return capture


@torch.no_grad()
def boundary_test(trunk, model, cache, group):
    rows = [cache.turns[i] for i in group]
    prompts = [cache.prompt(r["student"]) for r in rows]
    inputs, lengths, _ = n.prompt.batch(
        trunk, prompts, device=trunk.device, completion=[r["y"] for r in rows], pad_to=8
    )

    def run():
        h = f.last(n.full(trunk, inputs).last_hidden_state, lengths)
        z = model.probe(h) if model.probe is not None else h
        return h, z

    changed = 0
    with model.reader.apply_to(trunk):
        h, z = run()
        for i, (t, row) in enumerate(zip(lengths, rows, strict=True)):
            tail = inputs["input_ids"][i, t : t + len(row["y"]) - 1]
            tail.copy_((tail + 131) % n.prompt.PAD)
            changed += len(tail)
        h2, z2 = run()
    if changed == 0 or not torch.equal(h, h2) or not torch.equal(z, z2):
        raise ArithmeticError("Future marks contaminated the last prompt state")
    return dict(
        cases=len(rows),
        changed=changed,
        last_delta=0,
        forecast_delta=0 if model.probe is not None else None,
    )


def teacher(prefix, protocol):
    clock = c.start()
    path = fresh("teacher")
    if BANK.exists():
        raise FileExistsError(BANK)
    c.check(E / "protocol.md", protocol)
    source = c.closed("prefix.json", prefix)
    spec, recs, counts = features.parts(source["trial"], source["parts"])
    assert source["counts"] == counts and spec["order"] == source["order"]
    bindings = {
        **source["bindings"],
        str(c.E / "prefix.json"): prefix,
        str(E / "protocol.md"): protocol,
        **c.pins(CODE),
    }
    gpu = {}
    with prepare.Planes("fit", spec["planes"]) as cache:
        order = schedule(cache, source)
        keys, indices = f.answers(cache.turns)
        with device.open_reader(gpu) as trunk:
            start = device.tick()
            bank, stats = f.encode(trunk, keys, indices)
            elapsed = device.tick() - start
            assert bank.shape == (len(keys), 2048) and len(indices) == 32768
            trial = preflight(trunk, cache, order, recs, bank, indices)
        assert gpu["base"] == spec["gpu"]["base"]
        pin = c.install(
            BANK,
            lambda stream: stream.write(
                save(dict(bank=bank.cpu().contiguous(), index=torch.tensor(indices)))
            ),
        )
    c.verify(bindings)
    report = dict(
        bindings=bindings,
        order=source["order"],
        planes=spec["planes"],
        prefix=prefix,
        trial=trial,
        stats=stats,
        gpu=gpu,
        encoding_s=elapsed,
        bank=pin,
        bytes=BANK.stat().st_size,
        labels=c.digest(c.orjson.dumps([keys, indices])),
        cost=c.cost(clock),
    )
    print("ready", c.save(path, report), stats, flush=True)


def targets(cache, meta, arm, where):
    keys, indices = f.answers(cache.turns)
    assert c.digest(c.orjson.dumps([keys, indices])) == meta["labels"]
    if arm == "small":
        return None, indices
    tensors = load_file(c.check(BANK, meta["bank"]))
    assert tensors["index"].tolist() == indices
    bank = tensors["bank"].to(where)
    assert bank.shape == (len(keys), 2048) and torch.allclose(
        bank.norm(dim=1), torch.ones(len(keys), device=where), atol=2e-6
    )
    return bank, indices


def profile(rows):
    return [
        dict(
            **{
                ("mean_predictor_norm" if k == "signal" else k): v for k, v in r.items()
            },
            correct=sum(q["correct"] for q in rows[r["first"] - 1 : r["last"]]),
            mean_classes=sum(q["classes"] for q in rows[r["first"] - 1 : r["last"]])
            / fit.BEAT,
        )
        for r in fit.regroup([{**s, "signal": s["predictor_norm"]} for s in rows])
    ]


def train(trunk, arm, meta, cache, order, recs, clock, stamp):
    net = f.Learner(trunk, arm)
    pin = meta["trial"][arm]
    assert (
        learn.digest(net.state_dict()) == pin["initial"]
        and count(net) == pin["fit_parameters"]
    )
    bank, indices = targets(cache, meta, arm, trunk.device)
    opt = net.optimizer()
    progress = W / (arm + ".continuation")
    rows, attempts = (
        fit.restore(net, opt, progress, stamp) if progress.exists() else ([], [])
    )
    start = len(rows)
    attempts.append(dict(resumed=start, cost=None))
    now = device.tick()
    for t in range(start, learn.STEPS, blocks.STRIDE):
        with block(recs, order, t) as fd:
            for i, groups in enumerate(order[t : t + blocks.STRIDE], t):
                assert i == len(rows)
                row = step(trunk, net, opt, fd, cache, i, groups, bank, indices)
                rows.append(row)
                if i < 2 or (i + 1) % 16 == 0:
                    print(
                        arm,
                        i + 1,
                        *[
                            round(row[k], 5)
                            for k in ("ce", "contrast", "norm", "correct")
                        ],
                        round(device.tick() - now, 3),
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
        if len(rows) % fit.BEAT == 0:
            attempts[-1]["cost"] = c.cost(clock)
            fit.checkpoint(net, opt, rows, attempts, progress, stamp)
    elapsed = device.tick() - now
    fit.audit(rows, order, cache.turns)
    assert all(p.grad is None and not p.requires_grad for p in trunk.parameters())
    assert not net.reader.in_use and all(
        torch.isfinite(t).all() for t in net.parameters()
    )
    state = {
        k: v.detach().cpu().contiguous() for k, v in net.reader.state_dict().items()
    }
    assert learn.digest(state) != pin["reader_initial"] and count(net.reader) == 1556480
    return state, rows, attempts, elapsed


def files(arm):
    if arm not in f.ARMS:
        raise ValueError(arm)
    return W / (arm + ".safetensors"), E / (arm + ".jsonl.gz")


def run(arm, teacher_pin):
    clock = c.start()
    dest = fresh(arm)
    weights, ledger = files(arm)
    if weights.exists() or ledger.exists():
        raise FileExistsError(weights)
    meta = load("teacher", teacher_pin)
    source = c.closed("prefix.json", meta["prefix"])
    spec, recs, counts = features.parts(source["trial"], source["parts"])
    assert source["counts"] == counts and meta["order"] == source["order"]
    bindings = {**meta["bindings"], str(E / "teacher.json"): teacher_pin}
    stamp = c.digest(c.orjson.dumps([arm, bindings], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Planes("fit", spec["planes"]) as cache:
        order = schedule(cache, source)
        with device.open_reader(gpu) as trunk:
            state, rows, attempts, elapsed = train(
                trunk, arm, meta, cache, order, recs, clock, stamp
            )
    assert gpu["base"] == spec["gpu"]["base"]
    c.verify(bindings)
    final = c.install(weights, lambda fd: fd.write(save(dict(sorted(state.items())))))
    steps = c.rows(ledger, rows)
    assert list(c.consume(ledger, steps)) == rows
    rec = dict(
        arm=arm,
        bindings=bindings,
        cost=c.cost(clock),
        teacher=teacher_pin,
        gpu=gpu,
        counts=counts,
        initial=meta["trial"][arm]["reader_initial"],
        terminal=learn.digest(state),
        stamp=stamp,
        order=meta["order"],
        training_parameters=meta["trial"][arm]["fit_parameters"],
        rank=f.RANK,
        coefficient=f.WEIGHT if arm == "forecast" else 0.0,
        serving_parameters=sum(t.numel() for t in state.values()),
        ledger=steps,
        trace=profile(rows),
        weights=final,
        bytes=weights.stat().st_size,
        attempts=attempts,
        seconds=elapsed,
    )
    assert learn.digest(load_file(weights)) == rec["terminal"]
    print("trained", arm, c.save(dest, rec), flush=True)


def verify(arm, pin):
    meta = load(arm, pin)
    weights, ledger = files(arm)
    steps = list(c.consume(ledger, meta["ledger"]))
    fit.audit(steps, range(learn.STEPS))
    assert (
        profile(steps) == meta["trace"]
        and sum(r["labels"] for r in steps) == meta["counts"]["labels"]
    )
    assert (
        meta["arm"] == arm
        and meta["initial"] != meta["terminal"]
        and meta["rank"] == f.RANK
    )
    state = load_file(c.check(weights, meta["weights"]))
    assert (
        learn.digest(state) == meta["terminal"]
        and sum(t.numel() for t in state.values())
        == meta["serving_parameters"]
        == 1556480
    )
    return meta


if __name__ == "__main__":
    if sys.argv[1] == "teacher":
        teacher(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
