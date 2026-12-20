"""Check the real transformer and optimizer, then cache only frozen causal states."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from equisymbol.visual_dialogue import network, prompt
from research.visual_dialogue import blocks, learn
from . import project as p, learning as l, machine as m
from .study import R, start, publish, receipt, FITS

CODE = R / "freeze.py"


def bound():
    return m.bound(CODE, R / "fit.py")


def prepared(trunk, bank, group):
    queries = [bank.prompt(bank.rows[i]["student"]) for i in group]
    labels = [bank.rows[i]["y"] for i in group]
    args, q, _ = prompt.batch(
        trunk, queries, device=trunk.device, completion=labels, pad_to=8
    )
    return args, q, labels


@torch.no_grad()
def freeze(trunk, bank, group):
    args, q, y = prepared(trunk, bank, group)
    x = network.encode(trunk, args)
    # Use the existing activation container. Its extra field stores the frozen
    # last prompt vector for an independent address check, never a second teacher.
    last = x[
        torch.arange(len(q), device=x.device), torch.tensor(q, device=x.device) - 1
    ]
    return x, args["position_ids"], last, q, y


def recover(fd, trunk, bank, t, j, g):
    rows = [bank.rows[i] for i in g]
    lengths = [len(r["student"]["ids"]) for r in rows]

    def get(name):
        return fd.get_tensor(blocks.key(t, j, name))

    for name, ref in blocks.describe(g, lengths, [r["y"] for r in rows]).items():
        z = get(name)
        if z.dtype != ref.dtype or not torch.equal(z, ref):
            raise ValueError("Mismatched token, row or length in the cache")
    x, pos, last = get("x"), get("pos"), get("teacher")
    dims = (len(rows), p.shape(rows))
    if not (
        x.shape == (*dims, 2048)
        and pos.shape == (4, *dims)
        and x.dtype == last.dtype == torch.bfloat16
        and pos.dtype == torch.long
        and torch.equal(last, x[torch.arange(len(rows)), torch.tensor(lengths) - 1])
    ):
        raise ValueError("Unexpected activation or prompt addresses")
    return rows, x.to(trunk.device), pos.to(trunk.device)


def real_check(trunk, model, bank, g):
    samples = [bank.rows[i] for i in g]
    args, q, labels = prepared(trunk, bank, g)
    with torch.no_grad():
        x = network.encode(trunk, args)
        ref = network.full(trunk, args).last_hidden_state
        idx = l.positions(samples, x.shape[1], x.device)
        check, view, mem = l.complete(trunk, model, x, args["position_ids"], idx)
        err = (ref - check).abs().max().item()
        if err:
            raise ArithmeticError("Nonzero initial residual")
        replacement = {**args, "input_ids": args["input_ids"].clone()}
        for i, (k, y) in enumerate(zip(q, labels, strict=True)):
            r = replacement["input_ids"][i, k : k + len(y) - 1]
            r.add_(41).remainder_(prompt.PAD)
        if torch.equal(args["input_ids"], replacement["input_ids"]):
            raise ValueError("No negative control")
        different = network.encode(trunk, replacement)
        rerun, other, _ = l.complete(trunk, model, different, args["position_ids"], idx)
        prompt_error = max(
            (ref[i, :k] - rerun[i, :k]).abs().max().item() for i, k in enumerate(q)
        )
        attention_error = (
            (view.probabilities[:, 0] - other.probabilities[:, 0]).abs().max().item()
        )
        if prompt_error or attention_error:
            raise ArithmeticError("A future answer entered the first decision")
        return dict(
            positions=x.numel() // x.size(-1),
            decisions=sum(map(len, labels)),
            split_max=err,
            changed_positions=int(
                (replacement["input_ids"] != args["input_ids"]).sum()
            ),
            first_max=prompt_error,
            attention_max=attention_error,
            keys=int(mem.valid.sum()),
        )


@torch.inference_mode()
def compare_cache(trunk, model, bank, i):
    """On one unpadded prompt replay genuine feedback and compare all logits."""
    r = bank.rows[i]
    query = bank.prompt(r["student"])
    args, q, _ = prompt.batch(trunk, [query], device=trunk.device, completion=[r["y"]])
    x = network.encode(trunk, args)
    idx = l.positions([r], x.size(1), x.device)
    states, view, _ = l.complete(trunk, model, x, args["position_ids"], idx)
    whole = network.projector(trunk, states[0, q[0] - 1 :])
    args, _, _ = prompt.batch(trunk, [query], device=trunk.device, pad_left=True)
    route = model.observe([query])
    cache = None
    scores = []
    with route.apply_to(trunk):
        for code in r["y"]:
            output = trunk(**args, use_cache=True, past_key_values=cache)
            cache = output.past_key_values
            scores.append(network.projector(trunk, output.last_hidden_state[:, -1]))
            args = network.next_input(
                args["attention_mask"],
                args["position_ids"],
                torch.tensor([[code]], device=x.device),
            )
    cached = torch.cat(scores)
    gap = (cached.float() - whole.float()).abs()
    diff = (torch.stack(route.history, 1) - view.probabilities).abs()
    if (
        not torch.isfinite(gap).all()
        or not torch.isfinite(diff).all()
        or cached.shape != whole.shape
    ):
        raise ArithmeticError("Non-finite scores")
    return dict(
        id=r["id"],
        positions=len(scores),
        vocabulary=cached.size(1),
        mean_abs=float(gap.mean()),
        max_abs=float(gap.max()),
        attention_max=float(diff.max()),
        unequal_best=int((cached.argmax(-1) != whole.argmax(-1)).sum()),
    )


def trial(pin):
    tick = start("trial", budget=20)
    code = bound()
    data = {"bindings": code, "projection": pin, "hardware": {}}
    with p.Bank(pin) as bank, m.restore(data["hardware"]) as trunk:
        model, op = l.create(trunk)
        data["start"] = learn.digest(model.state_dict())
        data["writer"] = sum(q.numel() for q in model.writer.parameters())
        data["look"] = sum(q.numel() for q in model.look.parameters())
        if (data["writer"], data["look"]) != (1556480, 1048576):
            raise ArithmeticError("Unexpected parameter count")
        wanted = bank.meta["schedule"]["trial"]
        items = []
        for t, j in wanted:
            if (t, j) in [(r["t"], r["j"]) for r in items]:
                continue
            items.append(
                dict(t=t, j=j, **real_check(trunk, model, bank, bank.steps[t][j]))
            )
        data["before"] = items
        del model, op
        tests = {}
        for arm in FITS:
            model, op = l.create(trunk)
            assert learn.digest(model.state_dict()) == data["start"]
            with TemporaryDirectory(dir=p.CACHE) as tmp:
                g = {}
                for j, group in enumerate(bank.steps[0]):
                    blocks.add(g, 0, j, group, freeze(trunk, bank, group))
                path = Path(tmp) / blocks.file(0)
                stat = blocks.export(path, g, 0, bank.steps[:1])
                del g
                with blocks.reader(path, stat, 0, bank.steps[:1]) as fd:
                    stream = (
                        recover(fd, trunk, bank, 0, j, group)
                        for j, group in enumerate(bank.steps[0])
                    )
                    step = l.update(
                        trunk, model, op, stream, arm, 1, len(bank.steps) * 2
                    )
            assert all(
                v.grad is not None and torch.isfinite(v.grad).all()
                for v in model.parameters()
            )
            second = l.update(
                trunk,
                model,
                op,
                (
                    ([bank.rows[i] for i in g], *freeze(trunk, bank, g)[:2])
                    for g in bank.steps[wanted[1][0]]
                ),
                arm,
                2,
                len(bank.steps) * 2,
            )
            model.eval()
            cache = compare_cache(trunk, model, bank, 0)
            tests[arm] = dict(
                step_one=step,
                step_two=second,
                post=learn.digest(model.state_dict()),
                cache=cache,
            )
            del model, op
        if tests["write"]["post"] == tests["follow"]["post"]:
            raise ArithmeticError("Missing predictive gradient")
        data.update(discarded=True, updates=tests)
    publish("trial", data, tick)


def prefix(pin):
    tick = start("prefix", budget=20)
    if p.MEM.exists():
        raise FileExistsError(p.MEM)
    pre = receipt("trial", pin)
    if bound() != pre["bindings"] or not pre["discarded"]:
        raise ValueError("Repeat preflight before using changed code")
    record = dict(
        bindings=pre["bindings"],
        trial=pin,
        projection=pre["projection"],
        hardware={},
        initial=pre["start"],
    )
    count = Counter()
    files = {}
    with p.Bank(pre["projection"]) as bank, m.restore(record["hardware"]) as trunk:
        t0 = m.now()
        p.MEM.mkdir(parents=True)
        steps = bank.steps
        for first in range(0, len(steps), blocks.STRIDE):
            part = steps[first : first + blocks.STRIDE]
            book = {}
            for i, step in enumerate(part, first):
                for j, g in enumerate(step):
                    values = freeze(trunk, bank, g)
                    blocks.add(book, i, j, g, values)
                    x = values[0]
                    count.update(
                        dict(
                            positions=x.size(0) * x.size(1),
                            decisions=sum(map(len, values[-1])),
                            requests=x.size(0),
                        )
                    )
                    del values, x
            name = blocks.file(first)
            out = blocks.export(p.MEM / name, book, first, part)
            count.update(bytes=out["bytes"])
            files[name] = out
            del book
            if first % 64 == 0 or first + len(part) == len(steps):
                print(
                    first + len(part),
                    len(steps),
                    dict(count),
                    round(m.now() - t0, 2),
                    flush=True,
                )
        stats = bank.meta["schedule"]
        if (
            count["positions"] != stats["padded_positions"]
            or count["decisions"] != stats["decisions"]
            or count["requests"] != len(bank.rows)
        ):
            raise ValueError("Incorrect cache coverage")
        record.update(
            files=files, summary=count, steps=len(steps), encoding_s=m.now() - t0
        )
    publish("prefix", record, tick)


if __name__ == "__main__":
    {"trial": trial, "prefix": prefix}[sys.argv[1]](sys.argv[2])
