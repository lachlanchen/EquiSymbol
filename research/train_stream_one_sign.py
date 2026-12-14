"""One small optical decision before a picture is cut. No language inputs."""

from __future__ import annotations
from math import cos, pi
from pathlib import Path
from time import perf_counter
import os
import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_one_sign import Single, cutoff, WEIGHTS, Sensor
from research import assemble_stream_one_sign as source
from research.stream_runtime import job
from research.stream_legend import sha, write, read
from research.train_stream_corpus import energy
from research.stream_foreign_features import resources

HERE = source.HERE
PUBLIC = source.EVIDENCE
OUT = PUBLIC / "fit.json"
FROZEN = HERE / "one.safetensors"
SEED = source.SEED
HALF = 512
PASSES = 4
BOUND = (
    "research/train_stream_one_sign.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/stream_foreign_features.py",
    "radial/stream_one_sign.py",
    "tests/test_stream_one_sign.py",
    "tests/test_train_stream_one_sign.py",
)


def controls():
    return {k: sha(k) for k in BOUND}


def admitted():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    q, p = map(int, (cg / "cpu.max").read_text().split())
    assert __debug__ and q <= 2 * p and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert (
        int((cg / "memory.max").read_text()) <= 9 * 2**30
        and int((cg / "memory.swap.max").read_text()) == 0
    )
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class Sheets:
    """Resample a single and two real signs. A shared camera hides the canvas margin.

    Signs keep their relative appearance. Render the same synthetic contact in
    both orientations, including almost square prints and narrow margins.
    """

    def __init__(self, plane):
        self.raw = plane
        self.device = plane.device
        coords = (torch.arange(48, device=self.device) - 23.5) / 24
        self.y, self.x = torch.meshgrid(coords, coords, indexing="ij")

    def __call__(self, idx, other, g):
        n = len(idx)
        if idx.shape != other.shape or not n:
            raise ValueError("Expect two equally large nonempty sets")
        r = torch.rand((24, n * 2, 1, 1), generator=g, device=self.device)
        split = torch.arange(2 * n, device=self.device)[:, None, None] >= n
        # A quarter of the time we retain all measurements on a positive.
        exact = (~split) & (r[0] < 0.25)
        vert = r[1] < 0.5
        angle = (r[2] - 0.5) * 0.38
        c, s = angle.cos(), angle.sin()
        left = self.x + (r[3] - 0.5) * 0.06
        top = self.y + (r[4] - 0.5) * 0.06
        u = c * left + s * top
        v = -s * left + c * top
        axis = torch.where(vert, v, u)
        across = torch.where(vert, u, v)
        # A rotation and mild shear affect both signs within a pair.
        axis = axis + (r[5] - 0.5) * 0.13 * across
        extent = 0.84 + 0.20 * r[6]
        offset = 0.27 + 0.30 * r[7]
        # Centre and spacing vary. A squeezed pair is a hard negative.
        center = (r[8] - 0.5) * 0.13
        y_pair = torch.where(r[9] < 0.40, 0.85 + 0.20 * r[10], 0.37 + 0.41 * r[10])
        x_pair = 0.365 + 0.17 * r[11]
        origin = axis - center
        a = origin / torch.where(split, x_pair, extent)
        b = across / torch.where(split, y_pair, 0.85 + 0.20 * r[12])

        def sample(x, y, ids):
            xy = torch.stack((torch.where(vert, y, x), torch.where(vert, x, y)), dim=-1)
            return F.grid_sample(
                self.raw.index_select(0, ids).float()[:, None],
                xy,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )[:, 0]

        x0 = torch.where(split, a + offset / x_pair, a)
        y0 = torch.where(split, b + (r[13] - 0.5) * 0.35, b)
        x1 = (a - offset / x_pair) * (0.78 + 0.44 * r[14])
        y1 = (b + (r[15] - 0.5) * 0.35) * (0.78 + 0.44 * r[16])
        ids = torch.cat([idx, idx])
        p = sample(x0, y0, ids)
        t = sample(x1, y1, torch.cat([other, other]))
        both = torch.where(split, torch.maximum(p, t), p)
        # Area and contrast exposure enter at the threshold boundary.
        threshold = 40 + 130 * r[17]
        mask = (both > threshold).float() * 255
        thin = r[18] < 0.5
        data = torch.where(thin, mask, both.round())
        data = torch.where(exact, self.raw.index_select(0, ids).float(), data)
        # The gate cannot rely on aspect. Some singles have wide margins.
        axis_ratio = torch.log(y_pair / x_pair)
        effect = torch.where(vert, -axis_ratio, axis_ratio)
        aspect = (r[19] - 0.5) * 0.45 + torch.where(split, effect, torch.zeros_like(effect))
        aspect = torch.where((r[20] < 0.45) | exact, 0.0, aspect)
        aspect = torch.where(r[21] < 0.1, (r[22] - 0.5) * 2, aspect)
        targets = (~split).float()
        return data, aspect.flatten(), targets.flatten()


def cycles(indices, generator):
    # Each margin-free source occurs once on its own and supplies a pair in
    # every pass. Partners are deranged by a nonzero cyclic shift.
    if len(indices) < 2:
        raise ValueError("At least two signs")
    keys = indices[torch.randperm(len(indices), generator=generator, device=indices.device)]
    partners = keys.roll(len(keys) // 2)
    for i in range(0, len(indices), HALF):
        yield keys[i : i + HALF], partners[i : i + HALF]


def validation(net, draw, indices, gen):
    net.eval()
    predictions = []
    total = 0
    with torch.inference_mode():
        for a, b in cycles(indices, gen):
            pixels, r, _ = draw(a, b, gen)
            pred = net(pixels, r).sigmoid().reshape(2, -1)
            predictions.append(pred.cpu())
            total += len(a)
    z = torch.cat(predictions, dim=1).numpy()
    assert total == len(indices) and np.isfinite(z).all()
    return z


def train(raw, links, device):
    draw = Sheets(torch.from_numpy(np.array(raw)).to(device))
    torch.manual_seed(SEED)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    cal_rng = torch.Generator(device=device).manual_seed(SEED + 2)
    train_ids, cal_ids = [
        torch.as_tensor(np.flatnonzero(links[:, 2] == s), device=device) for s in (0, 1)
    ]
    net = Single().to(device)
    count = sum(p.numel() for p in net.parameters())
    assert count < 100_000
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02, fused=True)
    budget = PASSES * ((len(train_ids) + HALF - 1) // HALF)
    step = 0
    result = []
    start = perf_counter()
    net = net.to(memory_format=torch.channels_last)
    for epoch in range(PASSES):
        totals = torch.zeros(4, device=device, dtype=torch.float64)
        net.train()
        for a, b in cycles(train_ids, rng):
            warm = min((step + 1) / max(1, int(0.03 * budget)), 1.0)
            frac = max(step / budget - 0.03, 0) / 0.97
            opt.param_groups[0]["lr"] = 0.002 * warm * (0.05 + 0.95 * 0.5 * (1 + cos(pi * frac)))
            x, r, target = draw(a, b, rng)
            opt.zero_grad(set_to_none=True)
            logits = net(x, r)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                y = logits.reshape(2, -1)
                totals += torch.stack(
                    [loss.detach() * len(target), norm, (y[0] > 0).sum(), (y[1] <= 0).sum()]
                ).double()
            step += 1
            if step % 128 == 0:
                assert bool(torch.isfinite(totals).all())
                print(
                    "step",
                    step,
                    round(float(loss.detach()), 4),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        nll, norms, pos, neg = totals.tolist()
        result.append(
            dict(
                epoch=epoch + 1,
                per_class=len(train_ids),
                loss=nll / (2 * len(train_ids)),
                norm_sum=norms,
                positive_hits=int(pos),
                negative_hits=int(neg),
            )
        )
        print(result[-1], flush=True)
    assert step == budget and all(bool(t.isfinite().all()) for t in net.state_dict().values())
    scores = validation(net, draw, cal_ids, cal_rng)
    cut = cutoff(scores[1])
    np.save(HERE / "calibration.npy", scores, allow_pickle=False)
    cal = dict(
        threshold=cut,
        per_class=len(cal_ids),
        score_digest=sha(HERE / "calibration.npy"),
        single=int((scores[0] > cut).sum()),
        false=int((scores[1] > cut).sum()),
    )
    assert cal["false"] <= len(cal_ids) // 100
    return net, dict(steps=step, passes=result, parameters=count, calibration=cal)


def verify(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Missing fit")
    trial = read(OUT)
    assert controls() == trial["code"] and trial["design"] == source.DESIGN
    assert sha(source.OUT) == trial["material"] and sha(FROZEN) == trial["weights"]
    cal = trial["calibration"]
    assert sha(HERE / "calibration.npy") == cal["score_digest"]
    scores = np.load(HERE / "calibration.npy", allow_pickle=False)
    assert cal["threshold"] == cutoff(scores[1])
    return trial


def main(pin):
    st = perf_counter()
    admitted()
    assert not FROZEN.exists() and not OUT.exists() and not (HERE / "calibration.npy").exists()
    code = controls()
    data, links = source.signs(pin)
    assert len(data) == 281195 + 14700
    with job(0.46) as owner:
        assert owner.gpus == (0,)
        start = energy(owner.gpus)
        net, info = train(data, links, owner.device)
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, FROZEN)
        assert not WEIGHTS.exists()
        restored = Sensor.open(FROZEN, sha(FROZEN), info["calibration"]["threshold"]).net
        assert all(
            torch.equal(x.cpu(), y)
            for x, y in zip(net.state_dict().values(), restored.state_dict().values(), strict=True)
        )
        torch.cuda.synchronize()
        run = resources(st)
        assert run["reserved"] <= 12 * 2**30 and run["wall_seconds"] <= 3600 and run["swap"] == 0
        stamp = dict(
            **info,
            weights=sha(FROZEN),
            size=FROZEN.stat().st_size,
            design=source.DESIGN,
            code=code,
            seed=SEED,
            material=pin,
            cost=run,
            energy=[start, energy(owner.gpus)],
        )
        assert controls() == code
        write(OUT, stamp)
        print(sha(OUT), info["calibration"], run, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
