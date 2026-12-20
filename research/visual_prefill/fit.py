"""Two frozen-backbone fits with identical printed questions in the same order."""

from contextlib import ExitStack
import math
import sys

from safetensors.torch import load_file, save
import torch

from . import freeze as f
from .freeze import p, learn, audit, previous, c, E, C, device, blocks
from .sources import W


def paths(arm):
    if arm not in learn.ARMS:
        raise ValueError(arm)
    return (
        E / f"{arm}.json",
        E / f"{arm}.jsonl.gz",
        W / f"{arm}.safetensors",
        W / (arm + ".state"),
    )


def starting(pin):
    pre = c.read(E / "prefix.json", pin)
    trial = c.read(E / "trial.json", pre["trial"])
    refs, parent = f.sources(pre["inputs"])
    assert refs == trial["bindings"] and pre["bindings"] == {
        **refs,
        str(E / "trial.json"): pre["trial"],
    }
    assert pre["gpu"]["base"] == parent["gpu"]["base"]
    return (
        {**pre["bindings"], str(E / "prefix.json"): pin, **c.pins([C / "fit.py"])},
        parent,
        pre,
    )


class Cached(ExitStack):
    def __init__(self, pre, cache):
        super().__init__()
        self.pre = pre
        self.cache = cache
        self.first = None
        table = load_file(c.check(f.BANK / f.POINTS, pre["teachers"]["sha256"]))
        self.points = table["targets"]
        self.center = table["center"]
        assert self.points.shape == (
            len(cache.turns),
            8,
            2048,
        ) and self.center.shape == (2048,)
        self.sequence = sum(p.epochs(len(cache.schedule)), [])
        self.actions = [
            sum(len(cache.turns[k]["y"]) for g in cache.schedule[i] for k in g)
            for i in self.sequence
        ]

    def stream(self, trunk, step):
        i = self.sequence[step]
        first = i // blocks.STRIDE * blocks.STRIDE
        if self.first != first:
            self.close()
            name = blocks.file(first)
            order = self.cache.schedule[first : first + blocks.STRIDE]
            self.fd = self.enter_context(
                blocks.reader(f.BANK / name, self.pre["files"][name], first, order)
            )
            self.first = first
        for j, group in enumerate(self.cache.schedule[i]):
            if not 0 < len(group) <= 16:
                raise ValueError("Inconsistent batch")
            yield f.recover(self.fd, trunk, self.cache.turns, self.points, i, j, group)


def check_steps(arm, records, sequence, actions=None):
    if not records or len(records) > len(sequence):
        raise ValueError("Unexpected ledger length")
    for i, r in enumerate(records):
        correct = r["correct"]
        if not (
            r["step"] == r["k"] == i + 1
            and r["batch"] == sequence[i]
            and r["requests"] == 16
            and r["lr"] == learn.rate(i + 1)
            and r["actions"] >= r["requests"] * 2
            and (actions is None or actions[i] == r["actions"])
            and all(
                math.isfinite(r[k]) and r[k] >= 0.0
                for k in ("main", "avg_token", "norm")
            )
            and (
                (arm == "answer" and r["extra"] is None and correct is None)
                or (
                    arm == "anticipate"
                    and math.isfinite(r["extra"])
                    and r["extra"] >= 0
                    and 0 <= correct <= 128
                )
            )
        ):
            raise ValueError(f"Incomplete update {i+1}")


def totals(records):
    result = {}
    for name, part in [
        ("first", records[:1024]),
        ("second", records[1024:]),
        ("start", records[:128]),
        ("end", records[-128:]),
    ]:
        m = len(part)
        n = sum(r["actions"] for r in part)
        r = dict(
            requests=m * 16,
            actions=n,
            per_request=math.fsum(z["main"] for z in part) / m,
            per_action=math.fsum(z["avg_token"] * z["actions"] for z in part) / n,
            clips=sum(z["norm"] > 1 for z in part),
        )
        if part[0]["extra"] is not None:
            r.update(
                representation=math.fsum(z["extra"] for z in part) / m,
                hits=sum(z["correct"] for z in part),
                locations=128 * m,
            )
        result[name] = r
    return result


def fit(arm, pin):
    tick = c.start()
    path, jpath, weights, resume = paths(arm)
    if any(g.exists() for g in [path, jpath, weights]):
        raise FileExistsError(path)
    refs, parent, pre = starting(pin)
    stamp = dict(arm=arm, bindings=refs, seed=learn.SEED)
    gpu = {}
    with p.Cache(pre["inputs"]) as cache, Cached(pre, cache) as enc, device.open_reader(
        gpu
    ) as trunk:
        assert pre["gpu"]["base"] == gpu["base"] and len(enc.sequence) == learn.STEPS
        delta = f.base(trunk, parent)
        model, optimizer = learn.prepare(trunk.device, arm)
        initial = audit.digest(model.reader.state_dict())
        assert initial == c.read(E / "trial.json", pre["trial"])["arms"][arm]["initial"]
        params = dict(
            backbone=sum(k.numel() for k in trunk.parameters()),
            previous=sum(k.numel() for k in delta.parameters()),
            reader=sum(k.numel() for k in model.reader.parameters()),
            trainable=sum(k.numel() for k in model.parameters() if k.requires_grad),
        )
        params["serving"] = params["backbone"] + params["reader"] + params["previous"]
        steps, attempts = [], []
        if resume.exists():
            steps, attempts = previous.restore(model, optimizer, resume, stamp)
            check_steps(arm, steps, enc.sequence, enc.actions)
        center = enc.center.to(trunk.device)
        start = device.tick()
        attempts.append(
            dict(first=len(steps) + 1, invocation=c.cost(tick)["invocation"])
        )
        for i in range(len(steps), learn.STEPS):
            r = learn.update(
                trunk, delta, model, optimizer, enc.stream(trunk, i), arm, i + 1, center
            )
            steps.append(dict(step=i + 1, batch=enc.sequence[i], **r))
            if (i + 1) % previous.BEAT == 0:
                check_steps(arm, steps, enc.sequence, enc.actions)
                attempts[-1].update(last=i + 1, through_s=device.tick() - start)
                previous.checkpoint(model, optimizer, steps, attempts, resume, stamp)
                print(
                    arm,
                    i + 1,
                    round(math.fsum(x["main"] for x in steps[-128:]) / 128, 5),
                    round(device.tick() - start, 2),
                    flush=True,
                )
        assert audit.digest(delta.state_dict()) == parent["terminal"]
        assert all(
            p.grad is None and not p.requires_grad
            for module in (trunk, delta)
            for p in module.parameters()
        )
        state = {
            k: x.detach().cpu().contiguous()
            for k, x in model.reader.state_dict().items()
        }
        assert all(torch.isfinite(x).all() for x in state.values())
        terminal = audit.digest(state)
        assert terminal != initial
        joint = audit.digest(model.state_dict())
        elapsed = device.tick() - start

    trace = totals(steps)
    assert (
        trace["first"]["actions"]
        == trace["second"]["actions"]
        == pre["counts"]["actions"]
    )
    c.verify(refs)
    ledger = c.rows(jpath, steps)
    sealed = c.install(weights, lambda file: file.write(save(state)))
    print(
        arm,
        c.save(
            path,
            dict(
                **stamp,
                prefix=pin,
                initial=initial,
                terminal=terminal,
                full_state=joint,
                checkpoint=c.sha(resume),
                training_s=elapsed,
                parameters=params,
                attempts=attempts,
                gpu=gpu,
                ledger=ledger,
                weights=sealed,
                bytes=weights.stat().st_size,
                trace=trace,
                cost=c.cost(tick),
            ),
        ),
        params,
        trace,
    )


def check(arm, pin):
    path, jpath, weights, resume = paths(arm)
    receipt = c.read(path, pin)
    assert arm == receipt["arm"] and receipt["initial"] != receipt["terminal"]
    c.verify(receipt["bindings"])
    steps = list(c.consume(jpath, receipt["ledger"]))
    check_steps(arm, steps, sum(p.epochs(1024), []))
    assert len(steps) == learn.STEPS and receipt["trace"] == totals(steps)
    state = load_file(c.check(weights, receipt["weights"]))
    assert receipt["terminal"] == audit.digest(state)
    assert all(torch.isfinite(x).all() for x in state.values())
    return receipt


if __name__ == "__main__":
    fit(*sys.argv[1:])
