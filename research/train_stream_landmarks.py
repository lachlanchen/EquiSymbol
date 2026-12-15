"""Train two repeat weightings with the More question order, targets and optimizer."""

from __future__ import annotations
import os
from time import perf_counter
import sys

import torch
from safetensors.torch import load_file, save_file

from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from radial.stream_landmarks import Landmarks, ARMS, SEED, DESIGN
from pathlib import Path
from research import train_stream_parallel as prev
from research.emit_stream_inline import cpu
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/page-encoder/glance/landmarks/")
PRIVATE = Path(".local/stream-v1/page-encoder/glance/landmarks/")
REG = PUBLIC / "jobs-v2.json"
FIXED = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
CODE = (
    *prev.CODES,
    "research/train_stream_parallel.py",
    "research/train_stream_landmarks.py",
    "radial/stream_landmarks.py",
)
setup = prev.setup
prepare = prev.prepare
plan = prev.plan
earlier = prev.earlier


def initialize(parent, arm):
    net = Landmarks(arm)
    missing, unexpected = net.load_state_dict(parent.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == sorted(
        "extension." + k for k in net.extension.state_dict()
    )
    return net


def update(arm, model, opt, sources, i, cuda=True):
    if arm != model.extension.method:
        raise ValueError("Unexpected occurrence rule")
    return prev.update("more", model, opt, sources, i, cuda)


measured = prev.measured


def manifest(compiled):
    if not __debug__ or sha(prev.REG) != FIXED or sha(PUBLIC / "design.md") != DESIGN:
        raise ValueError("Changed paired reader or registered comparison")
    previous = prev.manifest(compiled)
    assert read(prev.REG) == previous
    with torch.random.fork_rng(devices=[]):
        net = Landmarks("budget")
    total = sum(p.numel() for p in net.parameters())
    assert total == 392226 and total - previous["parameters"] == 10560
    return dict(
        plan=DESIGN,
        paired=FIXED,
        compiled=compiled,
        earlier=previous["earlier"],
        total=previous["total"],
        arms=list(ARMS),
        rate=prev.RATE,
        seed=plan.SEED,
        endpoint=previous["parameters"],
        parameters=total,
        projection=earlier.signature(net.extension),
        extra_seed=SEED,
        control="more",
        code={k: sha(k) for k in CODE},
    )


def register(pin):
    if REG.exists() or pin != FIXED:
        raise ValueError("Require unchanged comparison")
    cpu()
    record = manifest(read(prev.REG)["compiled"])
    write(REG, record)
    print("registered", sha(REG), record["parameters"])


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown condition")
    return PUBLIC / f"{arm}.json", PRIVATE / arm


def guard(start, limit=3600):
    cost = earlier.guard(start)
    if (
        cost["wall_seconds"] >= limit
        or cost["cgroup_peak"] > 14 * 2**30
        or cost["allocated"] >= 18 * 2**30
    ):
        raise RuntimeError("Resource limit exceeded")
    return cost


@torch.no_grad()
def precheck(parent, net, sources):
    """Compare both CPU and GPU observations on the first real FIT page in each printing."""
    from radial.stream_landmarks import features

    records = []
    parent.eval()
    net.eval()
    # No RNG use before the parent's prescribed step, labels never enter the model.
    seen = set()
    for group, size, _, ids in sources[0]:
        if (group != "en") in seen:
            continue
        pairs = group != "en"
        seen.add(pairs)
        table = sources[1 + int(pairs)]
        ix = prev.interleave(ids[:1]) if pairs else ids[:1]
        page, _ = table.get(size, ix)
        # Even under no_grad a strided linear projection can dispatch
        # differently according to its weight's requires_grad bit. Test
        # exact equality under BOTH matched metadata settings. Do not
        # change the training path, optimizer or parent weights.
        assert all(not w.requires_grad for w in parent.parameters())
        assert all(w.requires_grad for w in net.parameters())
        try:
            original = parent(page, table.bank)
            frozen = net.requires_grad_(False)(page, table.bank)
            assert torch.equal(original, frozen)
            prepared = net.requires_grad_(True)(page, table.bank)
            trainable = parent.requires_grad_(True)(page, table.bank)
            assert torch.equal(trainable, prepared)
        finally:
            parent.requires_grad_(False)
            net.requires_grad_(True)
        mask = torch.isfinite(original)
        assert torch.equal(mask, torch.isfinite(prepared))
        mixed = (original[mask] - prepared[mask]).abs().max().item()
        f = features(page.source, page.sizes, net.extension.method)
        ref = features(page.source.cpu(), page.sizes.cpu(), net.extension.method)
        err = (ref - f.cpu()).abs().max().item()
        assert err <= 2.0**-22
        records.append(
            dict(
                paired=pairs,
                n=len(ix),
                initial_identical=True,
                trainable_identical=True,
                frozen_identical=True,
                mixed_flag_max_error=mixed,
                max_features_error=err,
                nonzero=ref.count_nonzero().item(),
            )
        )
        if len(seen) == 2:
            break
    assert len(records) == 2
    net.train()
    return records


def fit(pin, startpin, arm):
    start = perf_counter()
    target, root = paths(arm)
    if not __debug__ or target.exists() or not pin or sha(REG) != pin:
        raise ValueError("Need published registration, one fit per condition")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = energy(owner.gpus)
        meta = read(REG)
        assert meta == manifest(meta["compiled"])
        evidence = earlier.document("find", "shift", startpin, meta["earlier"], sha(earlier.ADMISSION))
        parent = Reader.load("shift", startpin, device=owner.device).layer
        initial = earlier.signature(parent)
        assert initial == evidence["final"]
        assert parent.dimensions()["total"] == meta["endpoint"]
        net = initialize(parent, arm)
        assert sum(p.numel() for p in net.parameters()) == meta["parameters"]
        assert earlier.signature(net.extension) == meta["projection"]
        origin = earlier.signature(net)
        opt = setup(net, owner.device)
        tags = dict(
            registration=pin,
            ancestor=startpin,
            arm=arm,
            initial=initial,
            origin=origin,
            projection=meta["projection"],
            parameters=meta["parameters"],
            torch=str(torch.__version__),
            total=meta["total"]["steps"],
        )
        sources = prepare(read(plan.REPORT), owner.device)
        checks = precheck(parent, net, sources)
        if root.exists():
            state = earlier.resume(root, net, opt, tags)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, history=[], runs=[])
        before = i = state["step"]
        session = dict(start=i, invocation=os.environ["INVOCATION_ID"], energy=entry)
        state["runs"].append(session)
        torch.cuda.synchronize()
        begin = since = perf_counter()
        acc = None
        for i in range(before + 1, tags["total"] + 1):
            val = update(arm, net, opt, sources, i)
            acc = val if acc is None else acc + val
            if i % 128 and i != tags["total"]:
                continue
            summary = measured(acc, i - before)
            moment = perf_counter()
            now = guard(start)
            session.update(step=i, seconds=moment - begin, resources=now)
            row = dict(begin=before, step=i, seconds=moment - since, **summary)
            state["history"].append(row)
            state["step"] = i
            print(
                arm,
                i,
                round(summary["nll"], 5),
                round(summary["exact"], 5),
                round(moment - since, 3),
                now["allocated"],
                flush=True,
            )
            if not i % 1024 or i == tags["total"]:
                earlier.save(root, net, opt, state)
            write(root / "progress.json", dict(step=i, record=row, job=tags))
            acc = None
            since = moment
            before = i
        terminal = read(root / "cursor.json")
        history = state["history"]
        assert history[0]["begin"] == 0 and i == terminal["step"] == tags["total"] == history[-1]["step"]
        assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
        assert sum(x["questions"] for x in history) == meta["total"]["presentations"]
        assert 2 * sum(x["pairs"] for x in history) == meta["total"]["new"] + meta["total"]["cmrc"]
        learned = earlier.signature(net)
        assert learned == terminal["tensors"] != origin
        assert earlier.signature(net.extension) != meta["projection"]
        base = Selector("shift")
        keys = base.state_dict().keys()
        base.load_state_dict({k: v for k, v in net.state_dict().items() if k in keys}, strict=True)
        assert earlier.signature(base) != initial
        serving = net
        final = earlier.signature(serving)
        file = root / "weights.safetensors"
        if not file.exists():
            save_file(earlier.weights(serving), str(file))
        restored = Landmarks(arm)
        restored.load_state_dict(load_file(str(file)), strict=True)
        assert earlier.signature(restored) == final
        write(root / "history.json", history)
        record = dict(
            **tags,
            steps=i,
            precheck=checks,
            final=final,
            learned=learned,
            served=sum(p.numel() for p in serving.parameters()),
            file=str(file),
            weights=sha(file),
            bytes=file.stat().st_size,
            recovery=sha(root / "cursor.json"),
            checkpoint=terminal["checkpoint"],
            history=history,
            progress=sha(root / "history.json"),
            runs=state["runs"],
            train_seconds=sum(h["seconds"] for h in history),
            last_energy=energy(owner.gpus),
            cost=guard(start),
        )
        write(target, record)
        print("fit", arm, sha(target), record["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
