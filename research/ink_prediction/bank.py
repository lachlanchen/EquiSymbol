"""Causal teacher histories and a shared prefix for all three fits.

A teacher view is paired to each student view at the same answer history.
Ragged teacher outputs have one state per decision, including completion.
"""

from pathlib import Path
from shutil import disk_usage
import os
import sys
import torch
from equisymbol.visual_dialogue import network as n, prompt
from research.visual_dialogue import common as c, blocks, prepare, learn
from research.reading_field import study as d
from . import study as s, learner as l

CACHE = Path("/var/tmp") / f"equisymbol-{os.getuid()}-ink-prediction-v1"
WATERMARK = 45 << 30


def check_room(path, needed):
    if disk_usage(path).free < WATERMARK + needed:
        raise OSError("Insufficient activation storage")


def private():
    CACHE.mkdir(mode=0o700, exist_ok=True)
    if (
        CACHE.is_symlink()
        or CACHE.stat().st_uid != os.getuid()
        or CACHE.stat().st_mode & 0o077
        or not CACHE.is_dir()
    ):
        raise OSError("Require a private activation directory")
    return CACHE


def site_count(labels):
    return sum(len(y) for y in labels)


def prompts(net, cache, group, view):
    src = [cache.turns[i] for i in group]
    labels = [r["y"] for r in src]
    args, q, _ = prompt.batch(
        net.model,
        [cache.prompt(r[view]) for r in src],
        device=net.lm_head.weight.device,
        completion=labels,
        pad_to=8,
    )
    return args, q, labels


@torch.no_grad()
def capture(net, cache, group):
    args, q, y = prompts(net, cache, group, "teacher")
    positions = l.select(n.full(net.model, args).last_hidden_state, q, y)[0]
    del args
    args, q, y = prompts(net, cache, group, "student")
    state = n.encode(net.model, args)
    return state, args["position_ids"], positions, q, y


def add(data, t, j, group, state):
    x, pos, teacher, q, y = state
    if not (
        len(group) == len(x) == len(q) == len(y)
        and x.ndim == 3
        and x.size(-1) == l.WIDTH
        and x.dtype == teacher.dtype == torch.bfloat16
        and teacher.shape == (site_count(y), l.WIDTH)
        and pos.shape == (4, *x.shape[:2])
        and pos.dtype == torch.long
    ):
        raise ValueError("Wrong activation block")
    items = blocks.describe(group, q, y)
    for key, v in (("x", x), ("pos", pos), ("teacher", teacher)):
        items[key] = v.detach().to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
    for key, v in items.items():
        name = blocks.key(t, j, key)
        if name in data:
            raise ValueError("Duplicate activation")
        data[name] = v


def load(fd, turns, t, j, group, device):
    samples = [turns[i] for i in group]
    q = [len(r["student"]["ids"]) for r in samples]
    y = [r["y"] for r in samples]

    def read(key):
        return fd.get_tensor(blocks.key(t, j, key))

    for k, v in blocks.describe(group, q, y).items():
        a = read(k)
        if a.dtype != v.dtype or not torch.equal(a, v):
            raise ValueError("Changed source, target or prompt")
    x, pos, teacher = map(read, ("x", "pos", "teacher"))
    if not (
        x.shape == (len(group), learn.size(samples).width, l.WIDTH)
        and x.dtype == teacher.dtype == torch.bfloat16
        and teacher.shape == (site_count(y), l.WIDTH)
        and pos.dtype == torch.long
        and pos.shape == (4, *x.shape[:2])
    ):
        raise ValueError("Changed layout")
    return x.to(device), pos.to(device), teacher.to(device), q, y


def make_block(net, cache, first, steps):
    tmp = {}
    for t, parts in enumerate(steps, first):
        for j, group in enumerate(parts):
            add(tmp, t, j, group, capture(net, cache, group))
    return blocks.export(CACHE / blocks.file(first), tmp, first, steps)


def prefix(trial):
    """Restart at committed eight-update blocks only. Hash every prior block again."""
    name = "prefix"
    start = s.begin(name, cuda=True)
    test = s.read("preflight", trial)
    assert test["passed"]
    bound = test["bindings"] | {str(s.path("preflight")): trial}
    spec = test["order"]
    private()
    log = CACHE / "completed"
    log.mkdir(mode=0o700, exist_ok=True)
    gpu = {}
    events = []
    restored = 0
    with prepare.Planes("fit", s.FIT) as cache:
        seq, stats = l.order(cache.turns)
        assert stats == spec
        target = (
            spec["padded_positions"] * (2 * l.WIDTH + 32)
            + spec["responses"] * (2 * l.WIDTH + 4)
        ) + (2 << 30)
        check_room(
            CACHE,
            max(0, target - sum(x.stat().st_size for x in CACHE.glob("*.safetensors"))),
        )
        with d.restore(s.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            l.classifier(net)
            elapsed = d.NOW()
            for i in range(0, len(seq), blocks.STRIDE):
                steps = seq[i : i + blocks.STRIDE]
                receipt = log / f"{i:04}.json"
                if receipt.exists():
                    x = c.read(receipt)
                    assert x["preflight"] == trial
                    with blocks.reader(CACHE / blocks.file(i), x["block"], i, steps):
                        pass
                    restored += len(steps)
                else:
                    check_room(CACHE, 2 << 30)
                    a = d.NOW()
                    record = make_block(net, cache, i, steps)
                    x = dict(
                        block=record,
                        preflight=trial,
                        seconds=d.NOW() - a,
                        invocation=os.environ["INVOCATION_ID"],
                    )
                    c.save(receipt, x)
                events.append(x)
                if not i or (i + blocks.STRIDE) % 32 == 0:
                    print(
                        "bank",
                        i + len(steps),
                        "wall",
                        round(d.NOW() - elapsed, 2),
                        "peak_MiB",
                        torch.cuda.max_memory_allocated() >> 20,
                        flush=True,
                    )
    s.publish(
        name,
        start,
        bound,
        preflight=trial,
        order=stats,
        initial=test["initial"],
        parameters=test["parameters"],
        rows=32768,
        blocks=events,
        resumed_steps=restored,
        bytes=sum(x["block"]["bytes"] for x in events),
        gpu=gpu,
    )


if __name__ == "__main__":
    prefix(*sys.argv[1:])
