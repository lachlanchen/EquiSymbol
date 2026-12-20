"""Two matched one-pass continuations of the released visual reader."""

from collections import Counter
from contextlib import ExitStack
import math
import sys

from safetensors.torch import load_file, save
import torch

from research.visual_dialogue import features, prepare
from . import freeze as f
from .freeze import p, c, device, previous, learn, blocks, loss, E, C
from .sources import W


def sequence(n, original, excluded):
    """Rehearse intact minibatches, never substitute one item for another."""
    remaining = (
        t
        for t, step in enumerate(original)
        if all(i not in excluded for group in step for i in group)
    )
    if n <= 0 or n % 2:
        raise ValueError("The training collection must supply pairs of batches")
    result = []
    for t in range(n):
        result.append((True, t))
        if t % 2:
            replay = next(remaining, None)
            if replay is None:
                raise ValueError("Insufficient intact rehearsal batches")
            result.append((False, replay))
    return result


def files(arm):
    if arm not in loss.MODES:
        raise ValueError(arm)
    return (
        E / f"{arm}.json",
        E / f"{arm}.jsonl.gz",
        W / f"{arm}.safetensors",
        W / f"{arm}.resume",
    )


class Stream(ExitStack):
    """Open one authenticated activation block per advancing training stream."""

    def __init__(self, cache, prefix=None, old=None):
        super().__init__()
        self.cache = cache
        self.start = self.fd = None
        self.prefix = prefix
        self.old = old
        if (prefix is None) == (old is None):
            raise ValueError("Use exactly one block store")

    def read(self, step, trunk):
        first = step // blocks.STRIDE * blocks.STRIDE
        if first != self.start:
            self.close()
            name = blocks.file(first)
            if self.old is None:
                root, rec = f.FOLDER, self.prefix
            else:
                k = first // features.STEPS
                root, rec = features.root(k), self.old[k]
            batch = self.cache.schedule[first : first + blocks.STRIDE]
            self.fd = self.enter_context(
                blocks.reader(root / name, rec["files"][name], first, batch)
            )
            self.start = first
        if self.old is None:
            yield from f.stream(self.fd, trunk, self.cache, step)
        else:
            for i, group in enumerate(self.cache.schedule[step]):
                yield blocks.fetch(
                    self.fd, self.cache.turns, step, i, group, trunk.device, 2048
                )


def audit(ledger, plan, counts=None):
    if not ledger or len(ledger) > len(plan):
        raise ValueError("Invalid training history")
    for index, record in enumerate(ledger):
        new, step = plan[index]
        if not (
            record["step"] == index + 1
            and record["new"] is new
            and record["source_step"] == step
            and record["lr"] == loss.lr(index + 1, len(plan))
            and all(math.isfinite(x) for x in record.values())
            and 0 <= record["above_half"] <= (4 if new else 0)
            and record["n"] == learn.EFFECTIVE
            and record["labels"] >= learn.EFFECTIVE
            and record["norm"] >= 0
            and record["ce"] >= 0
            and (new or record["fork"] == record["at_branch"] == 0.0)
            and (counts is None or counts[index] == record["labels"])
        ):
            raise ValueError(f"Invalid training step {index+1}")


def summarize(records):
    labels = sum(x["labels"] for x in records)
    return dict(
        requests=sum(x["n"] for x in records),
        steps=len(records),
        labels=labels,
        clipped=sum(x["norm"] > 1 for x in records),
        under_log_threshold=sum(x["above_half"] for x in records),
        position_nats=math.fsum(x["per_action"] * x["labels"] for x in records)
        / labels,
        **{
            k: math.fsum(r[k] for r in records) / len(records)
            for k in ("ce", "fork", "at_branch", "norm")
        },
    )


def overview(records):
    return {
        name: summarize([x for x in records if x["new"] is flag])
        for name, flag in (("new", True), ("rehearsal", False))
    }


def base(prefix):
    current = c.read(E / "prefix.json", prefix)
    c.verify(current["bindings"])
    refs, prior = f.source(current["inputs"], f.PRIOR, f.BASELINE)
    if current["bindings"] != {**refs, str(E / "trial.json"): current["trial"]}:
        raise ValueError("Preflight changed")
    refs.update(
        {
            str(E / "prefix.json"): prefix,
            str(E / "trial.json"): current["trial"],
            **c.pins([C / "fit.py"]),
        }
    )
    return current, refs, prior


def rehearsal():
    original = c.closed("prefix.json", f.PRIOR)
    oldspec, recs, counts = features.parts(original["trial"], original["parts"])
    assert original["counts"] == counts
    return oldspec, recs


def organize(old, new):
    _, _, skips = p.s.load(p.CHOICE)
    exclude = {x["row"] for x in skips}
    assert len(exclude) == len(skips) and exclude <= set(range(len(old.turns)))
    plan = sequence(len(new.schedule), old.schedule, exclude)
    assert len(plan) == 1536
    counts, tasks = [], Counter()
    for flag, t in plan:
        bank = new if flag else old
        ids = [i for g in bank.schedule[t] for i in g]
        if not flag:
            assert exclude.isdisjoint(ids)
            tasks.update(bank.turns[i]["task"] for i in ids)
        counts.append(sum(len(bank.turns[i]["y"]) for i in ids))
    return plan, counts, tasks


def train(arm, key, resume, clock, trunk, prior, streams, plan, counts):
    delta, op = f.init(trunk, prior)
    torch.manual_seed(p.s.SEED)
    if resume.exists():
        ledger, attempts = previous.restore(delta, op, resume, key)
        audit(ledger, plan, counts)
    else:
        ledger, attempts = [], []
    attempts.append(dict(resumed=len(ledger), cost=None))
    start = device.tick()
    for index in range(len(ledger), len(plan)):
        new, step = plan[index]
        stream = streams[new].read(step, trunk)
        row = loss.update(
            trunk, delta, op, stream, arm, new=new, step=index + 1, count=len(plan)
        )
        row["source_step"] = step
        assert row["labels"] == counts[index]
        ledger.append(row)
        if index < 2 or not len(ledger) % 32:
            print(
                "step",
                arm,
                len(ledger),
                round(row["ce"], 5),
                round(row["fork"], 5),
                round(row["norm"], 5),
                torch.cuda.max_memory_allocated(),
                round(device.tick() - start, 3),
                flush=True,
            )
        if len(ledger) % previous.BEAT == 0:
            attempts[-1]["cost"] = c.cost(clock)
            previous.checkpoint(delta, op, ledger, attempts, resume, key)
    elapsed = device.tick() - start
    assert len(ledger) == len(plan)
    audit(ledger, plan, counts)
    assert not any(x.requires_grad or x.grad is not None for x in trunk.parameters())
    assert not delta.in_use
    state = {k: v.detach().cpu().contiguous() for k, v in delta.state_dict().items()}
    assert sum(x.numel() for x in state.values()) == prior["parameters"]
    assert all(
        x.dtype == torch.float32 and torch.isfinite(x).all() for x in state.values()
    )
    assert learn.digest(state) != prior["terminal"]
    return state, ledger, attempts, elapsed


def fit(arm, pin):
    clock = c.start()
    result, steps, weight, resume = files(arm)
    if any(q.exists() for q in (result, steps, weight)):
        raise FileExistsError(result)
    current, refs, prior = base(pin)
    spec, recs = rehearsal()
    gpu = {}
    with p.Cache(current["inputs"]) as new, prepare.Planes(
        "fit", spec["planes"]
    ) as old:
        old.schedule, stats = features.order(old.turns)
        assert stats == spec["order"] == prior["order"]
        assert current["order"] == new.meta["order"]
        plan, counts, tasks = organize(old, new)
        identity = c.digest(c.orjson.dumps([plan, counts]))
        key = c.digest(
            c.orjson.dumps([arm, identity, refs], option=c.orjson.OPT_SORT_KEYS)
        )
        with device.open_reader(gpu) as trunk, Stream(new, prefix=current) as a, Stream(
            old, old=recs
        ) as b:
            state, ledger, attempts, elapsed = train(
                arm, key, resume, clock, trunk, prior, {True: a, False: b}, plan, counts
            )
    assert gpu["base"] == current["gpu"]["base"] == prior["gpu"]["base"]
    assert gpu["allocated_peak"] <= 19 << 30
    c.verify(refs)
    by = overview(ledger)
    assert by["new"]["labels"] == current["counts"]["decisions"]
    assert by["rehearsal"]["requests"] == sum(tasks.values()) == 8192
    history = c.rows(steps, ledger)
    assert list(c.consume(steps, history)) == ledger
    raw = save(dict(sorted(state.items())))
    digest = c.install(weight, lambda stream: stream.write(raw))
    final = learn.digest(load_file(c.check(weight, digest)))
    assert final == learn.digest(state)
    rec = dict(
        arm=arm,
        bindings=refs,
        stamp=key,
        prefix=pin,
        inputs=current["inputs"],
        seed=p.s.SEED,
        coefficient=loss.LAMBDA if arm == "fork" else 0.0,
        initial=prior["terminal"],
        parameters=prior["parameters"],
        order=identity,
        history=history,
        totals=by,
        rehearsal=tasks,
        training_s=elapsed,
        attempts=attempts,
        weights=digest,
        weight_bytes=len(raw),
        terminal=final,
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("fitted", arm, digest, c.save(result, rec), by, flush=True)
    resume.unlink(missing_ok=True)


def check(arm, receipt):
    path, ledger, weight, _ = files(arm)
    record = c.read(path, receipt)
    c.verify(record["bindings"])
    data = list(c.consume(ledger, record["history"]))
    assert len(data) == 1536 and record["arm"] == arm
    plan = [(r["new"], r["source_step"]) for r in data]
    audit(data, plan)
    counts = [r["labels"] for r in data]
    assert record["order"] == c.digest(c.orjson.dumps([plan, counts]))
    assert record["totals"] == overview(data)
    assert record["terminal"] != record["initial"]
    assert record["coefficient"] == (loss.LAMBDA if arm == "fork" else 0.0)
    state = load_file(c.check(weight, record["weights"]))
    assert learn.digest(state) == record["terminal"]
    return record


if __name__ == "__main__":
    fit(*sys.argv[1:])
