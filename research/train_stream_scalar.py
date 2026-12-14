"""A terminal scalar reader on the original schedule and masked physical inputs."""

from hashlib import sha256
from time import perf_counter
import math
import sys

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from radial.stream_scalar import ScalarLayer, split, RADIX
from research import train_stream_expansion as prior
from research import train_stream_reading_layer as base
from research.stream_reading_batches import Sequence, trace, rate, FILES, N, ALONE
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import read, sha, write

HERE = "research/train_stream_scalar.py"
CODE = "radial/stream_scalar.py"
PUBLIC = base.PUBLIC / "scalar"
LOCAL = base.LOCAL / "scalar"
DESIGN = "20a0d89c1fed1750e5eda57b7c03d4996efd52879cca3f195268e385e47a6dbd"
CARD = PUBLIC / "fit.json"
PATH = LOCAL / "model.safetensors"
SEED = 112738


def binding():
    files = [
        HERE,
        CODE,
        prior.HERE,
        "radial/stream_reading_layer.py",
        "research/stream_reading_batches.py",
        "research/stream_runtime.py",
        base.HERE,
        base.paths("field")[0],
        base.paths("field")[1],
        PUBLIC / "design.md",
        FILES / "alphabet.txt",
        FILES / "fit.npy",
        FILES / "fit.u16",
        base.FEATURES_DIR / "fit.safetensors",
    ]
    assert sha(PUBLIC / "design.md") == DESIGN and sha(base.paths("field")[0]) == prior.TRUNK
    return {str(f): sha(f) for f in files}


def index(device):
    alpha = (FILES / "alphabet.txt").read_text()
    assert len(set(alpha)) == len(alpha) == N
    return torch.tensor([split(ord(v)) for v in alpha], device=device)


def initial():
    torch.manual_seed(SEED)
    layer = ScalarLayer()
    pretrained = load_file(str(base.paths("field")[1]))
    layer.context.load_state_dict(
        {k: v for k, v in pretrained.items() if not k.startswith("head.")}, strict=True
    )
    return layer


def objective(z, claims, table):
    good = claims != -100
    target = table[claims.clamp_min(0)].masked_fill(~good[:, None], -100)
    terms = []
    exact = good.clone()
    for k, logits in enumerate(z.split(RADIX, -1)):
        terms.append(F.cross_entropy(logits.float(), target[:, k], ignore_index=-100, reduction="sum"))
        exact &= logits.detach().argmax(-1) == target[:, k]
    n = good.sum()
    loss = sum(terms) / n
    return loss, torch.stack([n.float(), exact.sum().float(), loss.detach() * n])


def learn(layer, inputs, table):
    x, mask, solo, truth, marks = inputs
    logits = layer(x, mask)
    extra = layer(solo)
    z = torch.cat((logits.flatten(0, 1), extra.flatten(0, 1)), dim=0)
    loss, stats = objective(z, truth, table)
    return loss, stats, marks


def verify(pin):
    if not __debug__ or sha(CARD) != pin:
        raise ValueError("A terminal scalar fit is required")
    x = read(CARD)
    assert sha(PATH) == x["weights"] and binding() == x["bindings"]
    y = base.check("field", prior.TRUNK, prior.OBS)
    assert x["draws"] == y["draws"] and x["order"] == y["passage"]["order"]
    return x


def restore(device, weights=PATH):
    net = ScalarLayer()
    net.load_state_dict(load_file(str(weights)), strict=True)
    return net.eval().requires_grad_(False).to(device)


def main(protocol):
    t = perf_counter()
    if (
        not __debug__
        or protocol != DESIGN
        or CARD.exists()
        or PATH.exists()
        or PATH.with_suffix(".part").exists()
    ):
        raise ValueError("Require a first run with the public design")
    before = binding()
    labels, history = prior.verify_schedule()
    order = history["passage"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    LOCAL.mkdir(exist_ok=True)
    with job(0.8) as run:
        if (
            run.world != 1
            or "4090" not in torch.cuda.get_device_name()
            or not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("Require one 4090")
        d = run.device
        model = initial()
        sizes = model.sizes()
        init = {name: v.detach().clone() for name, v in model.named_parameters()}
        model.train().to(d)
        table = index(d)
        stream = Sequence(d, True)
        bank = load_file(str(base.FEATURES_DIR / "fit.safetensors"), device=str(d))
        data, styles = bank["frozen"], bank["style"]
        total = len(stream.plan)
        assert total == order["steps"] == 30081
        opt = torch.optim.AdamW(
            [
                dict(params=model.context.parameters()),
                dict(params=[p for k, p in model.named_parameters() if not k.startswith("context.")]),
            ],
            lr=0.001,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
        )
        print("fit", total, sizes, flush=True)
        records = []
        digest = sha256()
        ticks = torch.zeros(4, device=d, dtype=torch.int64)
        stats = torch.zeros(4, device=d, dtype=torch.float64)
        clock = perf_counter()
        cells = 0
        for i, (width, ids) in enumerate(stream.plan, 1):
            trace(digest, width, ids)
            lr = rate(i, total)
            opt.param_groups[0]["lr"] = 0.25 * lr
            opt.param_groups[1]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            batch = stream.batch(width, ids, data, styles)
            with torch.autocast("cuda", torch.bfloat16):
                loss, observed, marks = learn(model, batch, table)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            ticks += marks
            stats[:3] += observed
            stats[3] = torch.maximum(stats[3], norm)
            if i in (1, 16, 128, total) or i % 512 == 0:
                n, h, s, peak = stats.tolist()
                cells += int(n)
                wall = perf_counter() - clock
                row = dict(
                    step=i,
                    cells=int(n),
                    correct=int(h),
                    loss=s / n,
                    norm=peak,
                    elapsed=wall,
                    allocated=torch.cuda.max_memory_allocated(),
                )
                assert (
                    math.isfinite(s + peak)
                    and row["allocated"] < 21 * 2**30
                    and perf_counter() - t < 14400
                )
                records.append(row)
                print(
                    i,
                    int(n),
                    round(h / n, 6),
                    round(s / n, 5),
                    round(wall, 2),
                    int(cells / wall),
                    flush=True,
                )
                stats.zero_()
        elapsed = perf_counter() - clock
        assert cells == sum(labels["fit"]["starts"][1]) + ALONE * total
        assert ticks.tolist() == history["draws"] and digest.hexdigest() == order["order"]
        saved = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        changes = {k: int((saved[k] != v).sum()) for k, v in init.items()}
        assert all(v.isfinite().all() for v in saved.values()) and changes["out.weight"] > 0
        tmp = PATH.with_suffix(".part")
        save_file(saved, str(tmp))
        terminal = restore("cpu", tmp)
        assert sizes == terminal.sizes() and all(
            torch.equal(v, terminal.state_dict()[k]) for k, v in saved.items()
        )
        assert binding() == before
        cost = resources(t)
        assert (
            cost["wall_seconds"] < 14400
            and cost["allocated"] < 21 * 2**30
            and cost["cgroup_peak"] < 20 * 2**30
            and not cost["swap"]
        )
        tmp.rename(PATH)
        write(
            CARD,
            dict(
                weights=sha(PATH),
                parameters=sizes,
                bytes=PATH.stat().st_size,
                trained=cells,
                isolated=ALONE * total,
                steps=total,
                order=digest.hexdigest(),
                draws=ticks.tolist(),
                bindings=before,
                protocol=protocol,
                observations=prior.OBS,
                initial=prior.TRUNK,
                seed=SEED,
                differences=changes,
                framework=torch.__version__,
                history=records,
                pass_seconds=elapsed,
                cost=cost,
            ),
        )
        print(sha(CARD), elapsed, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
