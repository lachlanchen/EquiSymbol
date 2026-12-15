"""Train a single pre-declared cross-impression encoder on training images only."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch
from safetensors.torch import save

from radial.ilm import mark_encoder as retrieval
from radial.ilm import mark_learning as learn
from research import prepare_ilm_impressions as data
from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.train_stream_corpus import energy

MODELS = Path("models/glyph-stream/impressions")
FITS = data.PUB / "fits"
FILES = [
    Path(__file__),
    Path(retrieval.__file__),
    Path(learn.__file__),
    Path("research/check_ilm_impressions.py"),
    Path("research/stream_runtime.py"),
    Path("research/stream_foreign_features.py"),
    Path("research/train_stream_corpus.py"),
    Path("research/stream_legend.py"),
    *data.CODE,
]
BLOCK = 512
CLIP = 1.0
WEIGHT_DECAY = 0.02
METRICS = (
    "paired_loss",
    "prediction_loss",
    "train_accuracy",
    "paired_cosine",
    "squared_mean_norm",
    "encoder_grad",
    "predictor_grad",
)


def tag(arm, seed):
    if arm not in learn.ARMS or seed not in learn.SEEDS:
        raise ValueError("Unknown condition or seed")
    return f"{seed}-{arm}"


def config(preparation, verified):
    if not __debug__ or sha(data.PREP) != preparation or sha(data.VERIFY) != verified:
        raise ValueError("Expected both original digests")
    r = read(data.VERIFY)
    spec = read(data.PREP)
    assert r["source"] == sha(Path("research/check_ilm_impressions.py"))
    assert r["preparation"] == preparation and not r["training_overlap"]
    assert r["training"] == spec["training"]["positions"] and r["unique"] == spec["training"]["images"]
    assert all(r["transfer"][name] >= 1024 for name in data.TEST)
    return dict(
        preparation=preparation,
        verification=verified,
        protocol=sha(data.PLAN),
        code={str(p.resolve().relative_to(Path.cwd())): sha(p) for p in FILES},
        steps=learn.STEPS,
        batch=learn.BATCH,
        peak=learn.PEAK,
        ramp=learn.WARM,
        min_fraction=learn.MIN_RATE,
        ema=learn.DECAY,
        decay=WEIGHT_DECAY,
        clip_each=CLIP,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
    )


def check_limit():
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    quota, period = map(int, (root / "cpu.max").read_text().split())
    assert 0 < quota <= 2 * period and not int((root / "memory.swap.max").read_text())
    assert int((root / "memory.max").read_text()) <= 12 * 2**30


def only_gpu(gpu):
    assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state(module):
    return {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}


def digest(module):
    return sha256(save(state(module))).hexdigest()


def size(module):
    return sum(x.numel() for x in module.parameters())


def optimize(obj, arm, optimizer, row, step, amp):
    for g in optimizer.param_groups:
        g["lr"] = learn.rate(step)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        loss, metrics = obj(arm, *row)
    loss.backward()
    # An auxiliary norm must never change the clipping multiplier of a
    # detached encoder through a shared norm calculation.
    norms = [
        torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP, foreach=True) for m in (obj.net, obj.head)
    ]
    optimizer.step()
    obj.follow()
    return torch.cat([metrics, torch.stack(norms)]).detach()


def train(gpu, prep, arm, seed, out):
    t = perf_counter()
    images, sizes = data.fit_images(prep)
    ix, v, order = learn.schedule(sizes, seed)
    ids, views, bank = [torch.from_numpy(x).to(gpu.device) for x in (ix, v, images)]
    torch.manual_seed(seed)
    rng = torch.Generator(device=gpu.device).manual_seed(seed + 1_000_000)
    model = learn.Course().to(device=gpu.device, memory_format=torch.channels_last)
    start = digest(model)
    assert digest(model.net.stem) == digest(model.teacher)
    optimizer = torch.optim.AdamW(
        [*model.net.parameters(), *model.head.parameters()],
        lr=learn.rate(1),
        weight_decay=WEIGHT_DECAY,
        fused=True,
    )
    assert learn.STEPS % BLOCK == 0
    window = torch.empty((BLOCK, len(METRICS)), device=gpu.device)
    torch.cuda.synchronize()
    t1 = perf_counter()
    rows = []
    for i in range(learn.STEPS):
        batch = learn.sample(bank, ids[i], views[i], rng)
        window[i % BLOCK] = optimize(model, arm, optimizer, batch, i + 1, True)
        if (i + 1) % BLOCK == 0:
            # Record every endpoint including the generator state and the
            # actual resampled pixels. No evaluation query enters this process.
            draw = sha256(rng.get_state().cpu().numpy().tobytes())
            for x in batch:
                draw.update(x.cpu().numpy().tobytes())
            m = window.cpu().numpy().astype(np.float64)
            if not np.isfinite(m).all():
                raise FloatingPointError(f"Nonfinite block through {i+1}")
            info = dict(
                step=i + 1,
                lr=learn.rate(i + 1),
                draw=draw.hexdigest(),
                **dict(zip(METRICS, m.mean(0).tolist(), strict=True)),
                seconds=perf_counter() - t1,
            )
            rows.append(info)
            print(
                arm,
                seed,
                info["step"],
                f'{info["seconds"]:.3f}s',
                f'acc={info["train_accuracy"]:.5f} pred={info["prediction_loss"]:.5f}',
                flush=True,
            )
    torch.cuda.synchronize()
    elapsed = perf_counter() - t1
    assert all(torch.isfinite(v).all() for v in state(model).values())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(save(state(model.net)))
    restored = retrieval.load_encoder(out, sha(out))
    assert digest(restored) == digest(model.net)
    return dict(
        arm=arm,
        seed=seed,
        ids_views=order,
        initial=start,
        weights=sha(out),
        bytes=out.stat().st_size,
        observations=learn.STEPS * learn.BATCH,
        parameters=dict(
            served=size(model.net),
            predictor=size(model.head),
            average=size(model.teacher),
            optimized=sum(p.numel() for p in model.parameters() if p.requires_grad),
        ),
        startup_seconds=t1 - t,
        update_seconds=elapsed,
        log=rows,
    )


def main(preparation, verified, arm, seed):
    t = perf_counter()
    check_limit()
    seed = int(seed)
    name = tag(arm, seed)
    target = MODELS / (name + ".safetensors")
    report = FITS / (name + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(name)
    header = config(preparation, verified)
    with job(0.72) as gpu:
        only_gpu(gpu)
        start = energy(gpu.gpus)
        result = train(gpu, preparation, arm, seed, target)
        finish = energy(gpu.gpus)
        assert header == config(preparation, verified)
        cost = resources(t)
        assert cost["wall_seconds"] < 5400 and cost["allocated"] < 18 * 2**30 and not cost["swap"]
        write(report, dict(config=header, **result, cost=cost, energy_mJ=[start, finish]))
        print(sha(report), result["weights"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
