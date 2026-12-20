"""Fit the feature predictor to actual oriented page images on one GPU."""

from collections import Counter
from io import BytesIO
import math
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
from safetensors import torch as st
import torch

from equisymbol.visual_dialogue import residual_grid as g
from research.visual_dialogue import device
from . import sources as data
from .sources import E, W, R, MODEL, SEED, c, ink, prompt

CACHE = Path.home() / ".cache/equisymbol/predictable-marks"
FEATURES = CACHE / "merged.bf16"
INDEX = W / "features.jsonl.gz"
MODEL_FILE = W / "prediction.safetensors"
STEPS = E / "updates.jsonl.gz"
BATCH = 2048
PASSES = 12
LR = 0.001
FILES = (
    R / "sources.py",
    R / "fit.py",
    MODEL,
    *device.DEVICE_CODE,
    "equisymbol/visual_trace.py",
)


@torch.no_grad()
def extract(trunk, proc, drawings, source, stream):
    total = 0
    for i, r in enumerate(source):
        if r["blocked"]:
            continue
        b = drawings.read(r["png"] + ".png")
        assert c.digest(b) == r["png"]
        with Image.open(BytesIO(b)) as im:
            assert ink.visual_hash(im) == r["group"]
            plane = prompt.Plane.prepare(proc, im.convert("RGB"), prompt.PAGE)
        grid = torch.tensor([plane.grid], device=trunk.device)
        images, _ = trunk.get_image_features(plane.values.to(trunk.device), grid)
        (image,) = images
        assert image.shape == (plane.length, g.WIDTH) and image.dtype == torch.bfloat16
        h, w = g.size(plane.grid)
        assert h * w == len(image)
        if not image.isfinite().all().item():
            raise ArithmeticError("Nonfinite visual direction")
        raw = image.detach().cpu().contiguous().view(torch.int16).numpy().tobytes()
        stream.write(raw)
        yield dict(
            id=r["id"],
            task=r["task"],
            split=r["split"],
            height=h,
            width=w,
            length=len(image),
            start=total,
            features=c.digest(raw),
        )
        total += len(image)
        if i % 256 == 0:
            print("picture", i, total, flush=True)


def project(pin):
    t = c.start()
    up = data.verified("sources", pin)
    out = E / "features.json"
    data.check_new(FEATURES, INDEX, out)
    files = {**up["bindings"], **c.pins(FILES), str(E / "sources.json"): pin}
    source = list(c.consume(data.TRAIN, up["training"]))
    gpu = {}
    with TemporaryDirectory(dir=CACHE) as folder, ZipFile(
        c.check(data.DRAWINGS, up["drawings"])
    ) as drawings:
        path = Path(folder) / FEATURES.name
        with device.open_reader(gpu) as trunk, path.open("xb") as stream:
            proc = device.pp.processor()
            meta = list(extract(trunk, proc, drawings, source, stream))
            stream.flush()
            os.fsync(stream.fileno())
        count = sum(x["length"] for x in meta)
        assert (
            count * g.WIDTH * 2 == path.stat().st_size
            and len(meta) == up["eligible"] + up["held"]
        )
        assert all(
            x["start"] == y["start"] + y["length"] for x, y in zip(meta[1:], meta)
        )
        c.verify(files)
        key = c.sha(path)
        ledger = c.rows(INDEX, meta)
        path.rename(FEATURES)
    result = dict(
        bindings=files,
        source=pin,
        cost=c.cost(t),
        gpu=gpu,
        images=len(meta),
        count=count,
        features=key,
        ledger=ledger,
        bytes=FEATURES.stat().st_size,
    )
    print("features", c.save(out, result), len(meta), count, flush=True)


def blocks(records):
    """Global addresses. Offset every image separately, without borrowing across pages."""
    bucket = []
    tasks = []
    counts = Counter()
    for r in records:
        a = g.stencil(r["height"], r["width"])
        assert a.n == r["length"]
        combined = torch.cat([a.corners, a.hidden[:, None]], dim=1) + r["start"]
        bucket.append(torch.cat([combined, a.flags.long()], dim=1))
        tasks.append(torch.full((len(a.hidden),), tuple(data.BUDGET).index(r["task"])))
        counts[r["task"]] += len(a.hidden)
    rows = torch.cat(bucket)
    if not len(rows):
        raise ValueError("A grid must contain a target")
    return rows, torch.cat(tasks), counts


def schedule(t, total):
    warm = max(1, math.ceil(total * 0.05))
    if t <= warm:
        return LR * t / warm
    return LR * (
        0.05 + 0.95 * (1 + math.cos(math.pi * (t - warm) / (total - warm))) / 2
    )


def fetch(x, rows):
    targets = g.unit(x[rows[:, :5]])
    return targets[:, :4], rows[:, 5:].float(), targets[:, 4]


@torch.no_grad()
def validation(x, net, held, tags):
    losses = []
    net.eval()
    for rows in held.split(BATCH):
        inputs, flags, y = fetch(x, rows)
        baseline = (inputs.mean(dim=1) - y).square().sum(dim=1)
        p = (net(inputs, flags) - y).square().sum(dim=1)
        losses.append(torch.stack((baseline, p), dim=1))
    results = torch.cat(losses).cpu().double()
    assert len(results) == len(tags) and results.isfinite().all()

    def summary(z):
        return dict(
            n=len(z),
            linear=z[:, 0].mean().item(),
            learned=z[:, 1].mean().item(),
            win=int((z[:, 0] > z[:, 1]).sum()),
            tie=int((z[:, 0] == z[:, 1]).sum()),
        )

    return dict(
        total=summary(results),
        tasks={
            name: summary(results[tags == i])
            for i, name in enumerate(data.BUDGET)
            if (tags == i).any()
        },
    )


def learn(x, net, train, passes=PASSES, batch=BATCH):
    opt = torch.optim.AdamW(
        net.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.02, fused=x.is_cuda
    )
    total = math.ceil(len(train) / batch) * passes
    done = 0
    net.train()
    for epoch in range(passes):
        order = torch.randperm(len(train), device=x.device)
        for ids in order.split(batch):
            rows = train[ids]
            inputs, flags, y = fetch(x, rows)
            opt.zero_grad(set_to_none=True)
            lr = schedule(done + 1, total)
            opt.param_groups[0]["lr"] = lr
            out = net(inputs, flags)
            loss = (out - y).square().sum(dim=1).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not torch.isfinite(norm).item() or not torch.isfinite(loss).item():
                raise ArithmeticError("Non-finite gradient or loss")
            opt.step()
            done += 1
            yield dict(
                step=done,
                epoch=epoch + 1,
                examples=len(ids),
                lr=lr,
                norm=float(norm),
                loss=loss.detach().item(),
            )
        print("pass", epoch + 1, done, total, flush=True)
    assert done == total


def fit(pin):
    t = c.start()
    up = data.verified("features", pin)
    out = E / "fit.json"
    data.check_new(STEPS, MODEL_FILE, out)
    files = {**up["bindings"], **c.pins(FILES), str(E / "features.json"): pin}
    records = list(c.consume(INDEX, up["ledger"]))
    assert len(records) == up["images"]
    train, _, nt = blocks([r for r in records if r["split"] == "train"])
    held, tags, nh = blocks([r for r in records if r["split"] == "check"])
    f = c.check(FEATURES, up["features"])
    assert len(train) + len(held) == sum(
        r["length"] - ((r["height"] + 1) // 2) * ((r["width"] + 1) // 2)
        for r in records
    )
    with device.job(0.78) as job:
        assert tuple(job.gpus) == (0,)
        initial = device.energy(job.gpus)
        begin = device.tick()
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        # Transfer in one direction. The projector and language model need not
        # be loaded while learning from their frozen visual states.
        mapped = torch.from_file(
            str(f), shared=False, size=up["count"] * g.WIDTH, dtype=torch.int16
        ).view(torch.bfloat16)
        x = mapped.reshape(-1, g.WIDTH).to(job.device)
        del mapped
        net = g.Predictor().to(job.device)
        train, held = train.to(job.device), held.to(job.device)
        start = device.tick()
        logs = list(learn(x, net, train))
        end = device.tick()
        evaluation = validation(x, net, held, tags)
        state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        params = sum(p.numel() for p in state.values())
        raw = st.save(state)
        again = g.Predictor()
        again.load_state_dict(st.load(raw), strict=True)
        assert all(torch.equal(state[k], p) for k, p in again.state_dict().items())
        after = device.tick()
        final = device.energy(job.gpus)
        gpu = dict(
            peak=torch.cuda.max_memory_allocated(),
            name=torch.cuda.get_device_name(),
            prepare_s=start - begin,
            steps_s=end - start,
            check_s=after - end,
            board_j=device.difference(initial, final),
            initial=initial,
            final=final,
        )
        if gpu["peak"] > 19 << 30:
            raise MemoryError("Registered device bound")
    c.verify(files)
    assert sum(e["examples"] for e in logs) == len(train) * PASSES
    receipt = dict(
        bindings=files,
        features=pin,
        source=up["source"],
        train=nt,
        held=nh,
        seed=SEED,
        passes=PASSES,
        batch=BATCH,
        steps=len(logs),
        parameters=params,
        evaluation=evaluation,
        torch=torch.__version__,
        updates=c.rows(STEPS, logs),
        weights=c.install(MODEL_FILE, lambda f: f.write(raw)),
        bytes=len(raw),
        gpu=gpu,
        cost=c.cost(t),
    )
    print("predictor", c.save(out, receipt), params, evaluation, flush=True)


def load(pin, device):
    info = data.verified("fit", pin)
    net = g.Predictor()
    net.load_state_dict(st.load_file(c.check(MODEL_FILE, info["weights"])), strict=True)
    return net.eval().requires_grad_(False).to(device), info


if __name__ == "__main__":
    fn, pin = sys.argv[1:]
    {"project": project, "fit": fit}[fn](pin)
