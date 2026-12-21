"""Change the loss alone on the same authenticated edited-page prefixes and original states."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import sys

import torch
from safetensors.torch import load_file, save_file

from equisymbol.visual_dialogue import ink_context as context
from research.stream_runtime import job
from research.follow_ink import machine
from research.visual_quote import study as old
from . import teacher, features
from .study import E, M, R, MODEL, SEED, c, receive, admission, publish, pins

MODES = ("predict", "place")
BATCH = 32
EPOCHS = 24
RATE = 0.001
FOLDER = MODEL / "heads"


def transfer(device):
    prior = old.receipt("fit", pins()["visual-quote/fit"])
    key = prior["files"]["predict"]
    return context.restore(old.W / "weights/predict.safetensors", key, device), key


def load_data(pin, device):
    meta = receive("features", pin)
    ref = receive("teacher", meta["teacher"])
    assert meta["source"] == ref["source"]
    source = load_file(c.check(features.FILE, meta["digest"]))
    teacher_rows = load_file(c.check(teacher.FILE, ref["digest"]))["teacher"]
    n = len(teacher_rows)
    xs = source["key"]
    count = source["count"]
    valid = torch.arange(4) < count[:, None]
    if (
        n != 3472
        or xs.shape != (n, 2, 4, 2048)
        or int(count.sum()) != 10403
        or not torch.equal(valid, teacher_rows.square().sum(-1) > 0)
    ):
        raise ValueError("Wrong input roster")
    return (
        meta,
        ref,
        tuple(
            t.to(device)
            for t in (source["query"], xs, valid, source["correct"], teacher_rows)
        ),
    )


def objective(head, batch, mode):
    """Use one query per call. Keep the two independent requests consecutive."""
    q, k, valid, y, targets = batch
    n, r, d = q.shape
    logp = head(
        q.reshape(-1, 1, d), k.flatten(0, 1), valid.repeat_interleave(r, dim=0)
    ).reshape(n, r, -1)
    acc = (logp.argmax(-1) == y).float().sum()
    if mode == "place":
        cost = -logp.gather(2, y[:, :, None]).mean()
    elif mode in ("equi", "scale"):
        # Only probabilities, position labels and, in the second arm, one number per page.
        residual = logp.exp() - (
            torch.arange(logp.shape[-1], device=y.device) == y[:, :, None]
        ).to(logp.dtype)
        brier = residual.square().sum(-1)
        cost = brier.mean() if mode == "equi" else (brier * targets[:, None]).mean()
    elif mode in ("predict", "rotate"):
        true = targets.gather(1, y[:, :, None].expand(-1, -1, d))
        cost = (logp.exp() @ targets - true).square().mean()
    else:
        raise ValueError(mode)
    return cost, acc


def train(initial, features, mode, permutations):
    model = deepcopy(initial).requires_grad_(True).train()
    optim = torch.optim.AdamW(
        model.parameters(), lr=RATE, weight_decay=0.01, fused=True
    )
    n = len(features[0])
    steps = len(permutations) * math.ceil(n / BATCH)
    k = 0
    record = []
    for epoch, index in enumerate(permutations, 1):
        losses = []
        hits = []
        norms = []
        for subset in index.split(BATCH):
            optim.param_groups[0]["lr"] = RATE * (
                0.55 + 0.45 * math.cos(math.pi * k / (steps - 1))
            )
            batch = tuple(a.index_select(0, subset) for a in features)
            optim.zero_grad(set_to_none=True)
            cost, ok = objective(model, batch, mode)
            cost.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optim.step()
            losses.append(cost.detach() * len(subset))
            hits.append(ok)
            k += 1
        avg = torch.stack(losses).sum().item() / n
        norm = torch.stack(norms).max().item()
        if not math.isfinite(avg + norm):
            raise ArithmeticError("Invalid update")
        record.append(
            dict(
                epoch=epoch,
                loss=avg,
                correct=int(torch.stack(hits).sum().item()),
                requests=2 * n,
                max_gradient=norm,
            )
        )
        if epoch == 1 or epoch % 6 == 0:
            print(mode, epoch, round(avg, 6), record[-1]["correct"], flush=True)
    assert k == steps
    return model.eval().requires_grad_(False), record, k


def main(pin):
    tick = admission("fit", 20)
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    with TemporaryDirectory(dir=MODEL) as stage:
        tmp = Path(stage) / "heads"
        tmp.mkdir()
        weights = {}
        reports = {}
        with job(0.78) as owner:
            assert len(owner.gpus) == 1
            device = owner.device
            start = machine.sample(owner.gpus[0])
            data, ref, signals = load_data(pin, device)
            initial, prior = transfer(device)
            num = sum(t.numel() for t in initial.parameters())
            if num != 262144:
                raise ValueError("Capacity")
            g = torch.Generator().manual_seed(SEED)
            permutations = torch.stack(
                [torch.randperm(len(signals[0]), generator=g) for _ in range(EPOCHS)]
            )
            permutation = c.digest(permutations.numpy().astype("<i8").tobytes())
            order = permutations.to(device)
            for mode in MODES:
                t = machine.now()
                trained, report, steps = train(initial, signals, mode, order)
                reports[mode] = dict(
                    epochs=report, updates=steps, elapsed_s=machine.now() - t
                )
                path = tmp / (mode + ".safetensors")
                save_file(
                    {k: x.cpu().contiguous() for k, x in trained.state_dict().items()},
                    path,
                )
                digest = weights[mode] = c.sha(path)
                restored = context.restore(path, digest, device)
                assert digest != prior and all(
                    torch.equal(x, restored.state_dict()[k])
                    for k, x in trained.state_dict().items()
                )
            after = machine.sample(owner.gpus[0])
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Allocation")
            name = torch.cuda.get_device_name()
        record = dict(
            source=data["source"],
            teacher=data["teacher"],
            features=pin,
            detector=ref["detector"],
            files=weights,
            initial=prior,
            parameters_each=num,
            seed=SEED,
            batch=BATCH,
            epochs=EPOCHS,
            order=permutation,
        )
        signature = c.save(tmp / "fit.json", record)
        tmp.rename(FOLDER)
    publish(
        "fit",
        dict(
            **record,
            signature=signature,
            report=reports,
            peak=peak,
            before=start,
            after=after,
            device=name,
        ),
        tick,
        E / "teacher.json",
        E / "features.json",
        E / "detector.json",
        R / "fit.py",
        R / "features.py",
        R / "teacher.py",
        M / "ink_context.py",
        M / "visual_quote.py",
        M / "lookback.py",
        old.E / "fit.json",
        FOLDER / "fit.json",
        "research/stream_runtime.py",
        "research/follow_ink/machine.py",
        *[FOLDER / (k + ".safetensors") for k in MODES],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
