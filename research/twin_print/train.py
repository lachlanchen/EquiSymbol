"""Two published layouts for each answer. Train the two gains side by side."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import sys
from time import perf_counter

import torch
from safetensors.torch import save
from equisymbol.visual_dialogue import (
    network as n,
    reading_gain as gain,
    question_contrast as contrast,
)
from research.visual_dialogue import common as c
from research.question_contrast import learning as l, engine as geom
from research.reading_rotation import precision
from . import study as s, engine as e, project

RECOVERY = s.W / "interruption.pt"
MOVES = "training-curve.jsonl.gz"
BEAT = 64


def persist(token, arms, steps, attempts):
    item = dict(
        token=token,
        steps=steps,
        attempts=attempts,
        identities=l.identities(arms),
        states={k: (m.state_dict(), o.state_dict()) for k, (m, o) in arms.items()},
    )
    with NamedTemporaryFile(dir=s.W, delete=False) as fp:
        name = Path(fp.name)
        try:
            torch.save(item, fp)
            fp.flush()
            os.fsync(fp.fileno())
            os.replace(name, RECOVERY)
        finally:
            name.unlink(missing_ok=True)


def restore(token, arms, total):
    data = torch.load(RECOVERY, map_location="cpu", weights_only=True)
    if (
        data["token"] != token
        or not 0 < len(data["steps"]) <= total
        or len(data["steps"]) % BEAT
    ):
        raise ValueError("Wrong recovery point")
    for k, (m, o) in arms.items():
        state, op = data["states"][k]
        m.load_state_dict(state, strict=True)
        o.load_state_dict(op)
    assert l.identities(arms) == data["identities"]
    return data["steps"], data["attempts"]


def guard(net, arms, origin):
    assert gain.identity(gain.snapshot(net.model)) == origin
    assert not any(u.requires_grad or u.grad is not None for u in net.parameters())
    assert not any(m.in_use for m, _ in arms.values())


@torch.no_grad()
def exact(net, page, args, delta):
    # Full forward versus the cached suffix, both with the fixed Plane update.
    logits = net.lm_head(
        contrast.select(
            n.full(net.model, args).last_hidden_state, page.lengths, page.replies
        )
    )
    original = l.scores(net, page, recompute=False)
    with delta.apply_to(net.model):
        zero = l.scores(net, page, recompute=False)
    assert torch.equal(logits, original) and torch.equal(original, zero)
    assert torch.isfinite(original).all()
    return dict(columns=original.shape[1], positions=len(original), exact=True)


def exports(net, arms):
    base = gain.stacked(gain.snapshot(net.model))
    result = {}
    for name, (delta, _) in arms.items():
        x = delta.freeze(net.model)
        if not all(torch.isfinite(v).all() for v in delta.parameters()):
            raise ArithmeticError("Nonfinite parameters")
        y = gain.stacked(x)
        result[name] = dict(
            sha=gain.identity(x),
            changed=int((base != y).sum()),
            maximum=float((base.float() - y.float()).abs().max()),
        )
    return result


def trial(net, cache, meta):
    data = cache.turns
    tasks = list(e.plan(data))
    examples = [q for r in data for q in r["lessons"]]
    worst = geom.worst(examples)
    arms = e.fresh(net.device)
    initial = l.identities(arms)
    assert len(set(initial.values())) == 1
    page, args = l.reading(net, cache, examples[worst["single"]], keep=True)
    full = exact(net, page, args, arms["mean"][0])
    masses = e.independent(net, page)
    derivative = e.gradient(net, page)
    del page, args
    first = e.step(net, cache, arms, tasks[0], 1, len(tasks))
    numerical = l.identities(arms)
    summary = exports(net, arms)
    # The first warm-up drive is O(3e-5), inside one bfloat16 rounding
    # interval. Test actual optimizer motion separately from deployment.
    assert all(numerical[k] != initial[k] for k in arms)
    assert all(
        any(torch.count_nonzero(z).item() for z in m.parameters())
        for m, _ in arms.values()
    )
    assert all(row["changed"] == 0 and row["maximum"] == 0 for row in summary.values())
    assert first["arms"]["mean"]["ce"] == first["arms"]["affinity"]["ce"]
    stress = e.step(
        net,
        cache,
        arms,
        [examples[i] for i in sorted(set(worst.values()))],
        2,
        len(tasks),
    )
    guard(net, arms, meta["origin"])
    return dict(
        initial=initial,
        parameters=numerical,
        first=first,
        passed=True,
        deployed=summary,
        stress=stress,
        longest=worst,
        full=full,
        gradient=derivative,
        coarse=masses,
        order=e.schedule(data),
    )


def verify(rows, cache):
    plan = list(e.plan(cache.turns))
    for i, (r, task) in enumerate(zip(rows, plan, strict=True), 1):
        assert r["update"] == i and r["lr"] == l.rate(i, len(plan))
        assert len(task) == r["questions"]
        assert r["labels"] == sum(len(x["target"]) for a in task for x in a["examples"])
        assert r["tokens"] == sum(
            len(x["turn"]["ids"]) + len(x["target"]) - 1
            for a in task
            for x in a["examples"]
        )
    totals = {k: sum(row[k] for row in rows) for k in ("questions", "tokens", "labels")}
    assert totals["questions"] == 4 * len(cache.turns)
    totals["images"] = totals["questions"] * 2
    totals["arms"] = {
        k: {
            key: sum(r["arms"][k][key] * r["questions"] for r in rows)
            / totals["questions"]
            for key in ["ce", "distance"]
        }
        for k in s.FITS
    }
    totals["plan"] = e.schedule(cache.turns)
    return totals


def run(net, cache, meta, check, token, start):
    data = cache.turns
    plan = list(e.plan(data))
    arms = e.fresh(net.device)
    assert check["order"] == e.schedule(data) and check["initial"] == l.identities(arms)
    if RECOVERY.exists():
        rows, attempts = restore(token, arms, len(plan))
    else:
        rows, attempts = [], []
    pos = len(rows)
    attempts.append(dict(begin=pos, host=None))
    before = perf_counter()
    for i in range(pos, len(plan)):
        row = e.step(net, cache, arms, plan[i], i + 1, len(plan))
        if i == 0:
            if any(
                r["changed"] != check["deployed"][k]["changed"]
                for k, r in exports(net, arms).items()
            ):
                raise ArithmeticError("First deployment mismatch")
            row["first_exact"] = (
                check["parameters"] == l.identities(arms) and row == check["first"]
            )
            if not row["first_exact"]:
                raise ArithmeticError("Recovered weights or first losses changed")
        if i + 1 == 32:
            warm = exports(net, arms)
            if any(not a["changed"] or not a["maximum"] for a in warm.values()):
                raise ArithmeticError("No visible movement after full warm-up")
            row["after_warmup"] = warm
            print(
                "bfloat16 changes at 32",
                {k: a["changed"] for k, a in warm.items()},
                flush=True,
            )
        rows.append(row)
        if (i + 1) % 16 == 0 or i == 0 or i + 1 == len(plan):
            print(
                "updates",
                i + 1,
                len(plan),
                "ce",
                [round(row["arms"][k]["ce"], 4) for k in s.FITS],
                "elapsed",
                round(perf_counter() - before, 2),
                "MiB",
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
        if (i + 1) % BEAT == 0:
            attempts[-1]["host"] = c.cost(start)
            persist(token, arms, rows, attempts)
    guard(net, arms, meta["origin"])
    info = verify(rows, cache)
    details = exports(net, arms)
    same = set()
    out = {}
    install = not s.BODY.exists()
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "weights"
        folder.mkdir()
        for name, (delta, _) in arms.items():
            used = delta.freeze(net.model)
            state = {k: v.cpu().contiguous() for k, v in used.items()}
            payload = save(state)
            dest = folder / e.file(name).name
            # Safetensors header order can differ. Bind the actual released bytes.
            if install:
                dest.write_bytes(payload)
            else:
                dest = e.file(name)
            pin = c.sha(dest)
            got = gain.read(dest, digest=pin)
            identity = gain.identity(got)
            assert identity == details[name]["sha"] and identity != meta["origin"]
            assert (
                details[name]["changed"] and rows[31]["after_warmup"][name]["changed"]
            )
            out[name] = dict(
                sha=pin,
                terminal=identity,
                changed=details[name]["changed"],
                max_abs=details[name]["maximum"],
                bytes=dest.stat().st_size,
            )
            same.add(identity)
        digest = c.rows(folder / MOVES, rows)
        if install:
            folder.rename(s.BODY)
        else:
            c.check(s.BODY / MOVES, digest)
    attempts[-1]["host"] = c.cost(start)
    return dict(
        steps=len(rows),
        totals=info,
        attempts=attempts,
        token=token,
        updates=out,
        distinct=len(same),
        curve=digest,
        order=check["order"],
        first_verified=rows[0]["first_exact"],
    )


def main(stage, data, cert, preflight=None):
    if stage not in ("trial", "fit") or (stage == "fit") != (preflight is not None):
        raise ValueError(stage)
    precision.fixed()
    t = s.begin(stage, gpu=True)
    record = s.read("data", data)
    bindings = e.bind(
        record, s.R / "train.py", "research/reading_rotation/precision.py"
    )
    if preflight:
        check = s.read("trial", preflight)
        assert (
            check["passed"]
            and check["cert"] == cert
            and check["data"] == data
            and check["bindings"] == bindings
        )
        bindings = bindings | s.bind(s.path("trial"))
    gpu = {}
    token = c.digest(c.orjson.dumps(bindings, option=c.orjson.OPT_SORT_KEYS))
    with project.Pages(record, True) as cache, e.loaded(gpu, cert) as net:
        torch.manual_seed(1200794)
        if stage == "trial":
            result = trial(net, cache, gpu)
        else:
            result = run(net, cache, gpu, check, token, t)
    s.publish(
        stage,
        t,
        bindings,
        data=data,
        cert=cert,
        trial=preflight,
        gpu=gpu,
        coefficients=gain.COUNT,
        learning_rate=[0.001, 0.0001],
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
