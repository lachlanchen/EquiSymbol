"""Original full schedule, teacher images, projections and initial model."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import numpy as np
import torch
from safetensors.torch import load_file

from radial import glyph_law, stream_whole_ink
from radial.ilm import redraw
from research import pack_stream_draws as atlas, schedule_stream_visible as sched
from research import stream_visible_training as learn
from research.glyph_law import reserve
from research.stream_legend import read, sha, write
from research.train_stream_pages import state_hash
from research.emit_stream_inline import receipt

PUBLIC = reserve.PUBLIC
LOCAL = reserve.LOCAL
INPUTS = PUBLIC / "inputs.json"
SEED = 8125901
DESIGN = "fe1afb1e9c5d1f053f507f8f78e9389282fe8aa2ad24b892a622c4be1692844b"
BATCHES = "4619d61d29ed504cf365a56c574afeb9ad91527126a8f8a955f0f192c4dc236d"
PARENT = "f9396a21b4ff61ae76f6e9751379d80164d59844764a89a75f974522cd707415"
BANK = "29dd4569ff5dbb6265fdc206dd9bb170924fe25b15a2deb03ed3359dc45e5791"
PANEL = "f2516aeb2d8d4e8b291d9b107949d1ff555b58266cfc945746966808b743937c"
PAPER = redraw.FOLDER / "projection.safetensors"
INITIAL = redraw.FOLDER / "writer.safetensors"
OFFSET = 165707
ARMS = ("repeat", "dense", "shared")
FACTOR = 2**30


def bounds(ram, cuda):
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    q, t = map(int, (root / "cpu.max").read_text().split())
    if (
        not __debug__
        or q > t
        or int((root / "memory.max").read_text()) > ram * FACTOR
        or int((root / "memory.swap.max").read_text())
        or torch.get_num_threads() != 1
        or len(os.sched_getaffinity(0)) != 1
        or bool(os.environ["CUDA_VISIBLE_DEVICES"]) != cuda
    ):
        raise ValueError("Require one pinned core, bounded memory and zero swap")
    return root


def authenticate():
    assert sha(PUBLIC / "design.md") == DESIGN and sha(PUBLIC.parent / "fit.json") == PARENT
    prior = read(PUBLIC.parent / "fit.json")
    assert prior["steps"] == OFFSET and prior["batches"] == BATCHES
    assert sha(PAPER) == redraw.PAPER and sha(INITIAL) == redraw.WEIGHTS
    reserve.verify(PANEL)
    sched.seal(BATCHES)
    atlas.open_seal(BANK)


def order():
    original = sched.stages()[0]
    rng = np.random.Generator(np.random.PCG64(SEED))
    schedule = original.subset(rng.permutation(len(original.batch)))
    c = schedule.describe()
    assert (c["updates"], c["requests"], c["actions"]) == (45147, 8396580, 634132504)
    h = sha256(schedule.rows.tobytes())
    h.update(schedule.batch.tobytes())
    return schedule, dict(**c, ordered=h.hexdigest(), offset=OFFSET, seed=SEED)


def stressful(schedule):
    batch = schedule.batch
    n = (batch["n"].astype("int64") + 1) // 2
    s, t = batch["s"].astype("int64"), batch["t"].astype("int64")
    return {
        name: int(score.argmax())
        for name, score in (
            ("long_source", s),
            ("long_answer", t),
            ("max_batch", n),
            ("max_active", batch["active"]),
            ("max_page", n * s),
            ("max_actions", n * t),
            ("joint", n * s * t),
            ("pressure", n * (s * 12 + t * 8)),
            ("illustrated", n * (s * 12 + t * 8) * (batch["method"] > 0)),
        )
    }


def pictures():
    return stream_whole_ink.read_pictures(BANK)


def initialized(arm, device):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(SEED)
    net = learn.pen.Writer()
    net.load_state_dict(load_file(str(INITIAL)), strict=True)
    head = None
    if arm == "repeat":
        data = load_file(str(PAPER))
        head = learn.prior.Names()
        head.load_state_dict({k[6:]: v for k, v in data.items() if k.startswith("names.")}, strict=True)
        head.eval().requires_grad_(False).to(device)
    else:
        w = pictures()
        assert len(w) == glyph_law.TOTAL and net.cfg.page.restore == glyph_law.WIDTH
        net.paint = (glyph_law.Dense if arm == "dense" else glyph_law.Shared)(w)
    return net.requires_grad_(True).train().to(device), head


def state(net):
    total = sum(p.numel() for p in net.parameters())
    paint = sum(p.numel() for p in net.paint.parameters())
    return dict(state=state_hash(net), parameters=total, paint=paint, backbone=total - paint)


def main():
    start = perf_counter()
    root = bounds(12, False)
    assert not INPUTS.exists()
    authenticate()
    schedule, spec = order()
    print("stages and parent intact", spec, flush=True)
    labels = load_file(str(atlas.TABLE))["labels"].long()
    ink = pictures()
    assert len(ink) == 37729 and len({v.tobytes() for v in ink.numpy()}) == len(ink)
    assert torch.arange(len(ink)).equal(labels[labels >= 0].unique())
    variants = {}
    for a in ARMS:
        net, head = initialized(a, "cpu")
        variants[a] = state(net)
        print(a, variants[a], flush=True)
        del net, head
    assert len(set(r["backbone"] for r in variants.values())) == 1
    assert [r["paint"] for r in variants.values()] == [262912, 9658624, 193440]
    raw = sched.Archive()
    data = learn.add_views("cpu")
    worst = stressful(schedule)
    counts = {}
    for i in sorted(set(worst.values())):
        count = written = 0
        for lane in range(2):
            source, program = raw.pack(schedule, i, lane)
            b = learn.observe(source, program, data, sched.SEED + 2 * (OFFSET + i + 1) + lane)
            draw = b.event == learn.pen.DRAW
            index = labels[torch.from_numpy(program[:, :, 1]).long()[draw]]
            assert (index >= 0).all() and torch.equal(ink[index], learn.as_bytes(b.ink[draw]))
            count += int((b.event != learn.pen.IGNORE).sum())
            written += int(draw.sum())
        assert count == int(schedule.batch[i]["active"])
        counts[i] = dict(
            active=count, draw=written, source=list(source.shape), program=list(program.shape)
        )
    usage = receipt(root, start)
    assert not usage["swap_bytes"] and usage["seconds"] < 2700
    write(
        INPUTS,
        dict(
            design=DESIGN,
            code=sha(__file__),
            parent=PARENT,
            weights=redraw.WEIGHTS,
            interpreter=redraw.PAPER,
            bank=BANK,
            panel=PANEL,
            schedule=BATCHES,
            plan=spec,
            variants=variants,
            stress=worst,
            batches=counts,
            cost=usage,
        ),
    )
    print("terminal", sha(INPUTS), flush=True)


if __name__ == "__main__":
    main()
