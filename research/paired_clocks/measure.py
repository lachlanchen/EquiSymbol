"""Compare two independently usable readers in alternating blocks on the same device."""

from pathlib import Path
from time import perf_counter_ns as now
import os
import sys
import torch
from research.line_replay import measure as graph
from research.line_replay.measure import m, c, Reader
from research.screen_energy import study as gp, readers

RULE = "3839df965471f781678cf37ad7a69486850fb584589407f3c31d9e3f103b7e26"
ORIGINAL = "e809d044f687aef38ae577ef759933c44176c276b0283a1561dd5b75416dd722"
REPLAY = "98dc4d301e8c53723044473127a6bc9c30512751452724caa8c59b878ec55e02"
PARENT = {
    "lines": m.s.REFERENCE,
    "8b": "a07764bc200f959b18c7e895c1e996531fe65bbfdd1f9b1c8287197e8875b6e9",
}
D = c.HOME / "paired-clocks"
A = c.BASE / "paired-clocks"
R = Path("research/paired_clocks")
ARMS = ("lines", "8b")
FILE = "requests.jsonl.gz"


def start(stage, *files):
    t = c.start()
    os.umask(0o077)
    assert (
        int(c.cost(t)["memory.max"]) <= 20 << 30
        and not (A / (stage + ".json")).exists()
    )
    D.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        D.is_dir()
        and D.stat().st_uid == os.getuid()
        and not D.is_symlink()
        and D.stat().st_mode & 0o077 == 0
    )
    return t, c.pins(
        [
            c.check(A / "protocol.md", RULE),
            R / "__init__.py",
            R / "measure.py",
            R / "check.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/screen_energy/emit.py",
            "research/line_replay/measure.py",
            "research/quick_reading/measure.py",
            "research/screen_energy/readers.py",
            c.check(graph.ROOT / "result.json", REPLAY),
            *[c.check(gp.path(k), p) for k, p in PARENT.items()],
            *files,
        ]
    )


def release(stage, t, b, **kwargs):
    c.verify(b)
    assert sum(p.stat().st_size for p in D.iterdir()) < 1 << 30
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    receipt = c.save(
        A / (stage + ".json"), dict(stage=stage, cost=cost, bindings=b, **kwargs)
    )
    print(stage, receipt, flush=True)


def ordered():
    for a in ARMS:
        yield -1, -1, ARMS.index(a), a
    for rep in range(2):
        for block in range(12):
            arms = ARMS[::-1] if (rep + block) % 2 else ARMS
            for position, arm in enumerate(arms):
                yield rep, block, position, arm


def restore():
    models = {}
    times = {}
    sync = torch.cuda.synchronize
    begin = now()
    base, eager = m.images.native("cuda:0", True)
    models["lines"] = Reader(base, eager.sensor)
    assert graph.decoder()[0] is not None
    sync()
    times["lines"] = now() - begin
    begin = now()
    models["8b"] = readers.Generator("8b")
    sync()
    times["8b"] = now() - begin
    return models, times


def run(arm, reader, jobs, images):
    sync = torch.cuda.synchronize
    ask = m.through if arm == "lines" else None
    sync()
    power = gp.energy.energy()
    begin = now()
    records = []
    for request in jobs:
        sync()
        t = now()
        x, y = images[request["page"]], images[request["question"]]
        memo = None
        try:
            if x is None or y is None:
                raise ValueError("Missing screen")
            if ask:
                value, memo = ask(reader, x, y)
            else:
                value, memo = reader.ask(x, y)
        except ValueError as exc:
            value = dict(stop="unavailable", message=str(exc), text=None)
        sync()
        records.append(dict(ref=request, reply=value, ns=now() - t))
        del memo
    sync()
    wall = now() - begin
    board = gp.energy.measure(power)
    assert (
        0 < sum(x["ns"] for x in records) <= wall
        and board["allocated"] < 23 << 30
        and board["joules"] > 0
    )
    return dict(records=records, wall=wall, board=board)


def main(pin):
    assert pin == RULE and os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    t, b = start("measure", *readers.resources("8b"))
    assert not (D / FILE).exists()
    assert not torch.cuda.is_initialized() and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    assert "4090" in torch.cuda.get_device_name(0)
    replay = c.read(graph.ROOT / "result.json", REPLAY)
    assert replay["qualified"]
    c.verify(replay["bindings"])
    prior = {k: gp.read(k, z) for k, z in PARENT.items()}
    for a in ARMS:
        c.verify(prior[a]["bindings"])
    assert prior["lines"]["render"] == prior["8b"]["render"]
    qs, images = m.original.queries(prior["lines"]["render"])
    blocks = m.partition(qs, True)
    assert len(blocks) == 12
    power = gp.energy.energy()
    readers_, setup = restore()
    load = gp.energy.measure(power)
    assert readers_["8b"].info == prior["8b"]["model"]
    print("ready", setup, load["allocated"], flush=True)
    runs = []
    for rep, block, order, key in ordered():
        jobs = qs["warm"] if rep == -1 else blocks[block]["intact"]
        r = run(key, readers_[key], jobs, images)
        runs.append(dict(rep=rep, block=block, order=order, arm=key, **r))
        print(
            rep,
            block,
            key,
            len(jobs),
            round(r["wall"] / 1e9, 3),
            round(r["board"]["joules"], 2),
            flush=True,
        )
    h = c.rows(D / FILE, runs)
    assert list(c.consume(D / FILE, h)) == runs
    release(
        "measure",
        t,
        b,
        setup_ns=setup,
        setup_meter=load,
        usage=readers_["lines"].usage(),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        readers=PARENT,
        shapes=REPLAY,
        render=prior["lines"]["render"],
        parameters={k: d["model"]["parameters"] for k, d in prior.items()},
        ledger=h,
        blocks=len(runs),
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
