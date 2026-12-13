"""Continue the letterpress detector on a fixed sequence of page fragments.

Pull the pixels back by the inverse map, but push the boxes forward.
Coordinate zero is a corner. Sampling takes place at pixel centres.
"""

from __future__ import annotations
import math
import sys
import time

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from radial.stream_letterpress import CellVotes, STEP, NORMAL
from research.stream_runtime import job
from research.stream_writing_draws import limits, resources
from research.stream_legend import sha, read, write
from research import prepare_stream_manuscript_views as src
from research.prepare_stream_manuscript_views import N, STEPS, REAL, SIMULATED, SEED, PARENT, PUB, ROOT


FIT = PUB / "detector.json"
AT = (STEPS // 2, STEPS)
GRID = N // STEP
HALO = 16 // STEP


def model_file(step):
    if step == 0:
        return PARENT
    if step not in AT:
        raise ValueError("unregistered detector snapshot")
    return ROOT / f"step-{step}.safetensors"


def files():
    return {
        name: sha(name)
        for name in (
            "research/train_stream_manuscript_detector.py",
            "research/stream_writing_draws.py",
            "research/stream_runtime.py",
            "radial/stream_letterpress.py",
            "radial/stream_inline.py",
        )
    }


def verify(pin):
    if not __debug__ or not pin or sha(FIT) != pin:
        raise ValueError("verify detector fit")
    info = read(FIT)
    assert info["views"] == sha(src.INDEX) and info["files"] == files()
    opt = read(src.INDEX)
    assert opt["source"] == src.pins() and opt["archive"] == sha(src.BANK)
    assert src.verify(opt["admission"])["train"] == opt["train"]
    assert info["updates"] == STEPS and info["seed"] == SEED
    assert info["states"] == {str(j): sha(model_file(j)) for j in (0, *AT)}
    return info


def square(device):
    x = torch.arange(N, device=device, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(x, x, indexing="ij")
    return torch.stack((x, y, torch.ones_like(x)), -1).view(1, -1, 3)


def pull(images, inverse, plane):
    count, h, w = images.shape
    points = (plane @ inverse.transpose(1, 2)).reshape(count, N, N, 2)
    points[..., 0].mul_(2.0 / w).sub_(1.0)
    points[..., 1].mul_(2.0 / h).sub_(1.0)
    return F.grid_sample(
        images[:, None], points, mode="bilinear", padding_mode="zeros", align_corners=False
    )


def push(rects, forward):
    transform = forward[:, :, :2]
    x = rects[:, :, :2] @ transform.transpose(1, 2) + forward[:, None, :, 2]
    wh = rects[:, :, 2:] @ transform.abs().transpose(1, 2)
    return torch.cat((x, wh), -1)


def target(boxes, axis):
    # Same heat surface as research.train_stream_letterpress.labels.
    # Include centres just outside the supervised region.
    n, _, _ = boxes.shape
    x, y, w, h = boxes.unbind(-1)
    ax = ((x[..., None] - axis) / w.clamp_min(1e-4)[..., None]).square()
    ay = ((y[..., None] - axis) / h.clamp_min(1e-4)[..., None]).square()
    ax.masked_fill_(((w <= 0) | (h <= 0))[..., None], 1.0e8)
    d, j = (ay[:, :, :, None] + ax[:, :, None, :]).min(1)
    chosen = boxes.gather(1, j.flatten(1)[..., None].expand(-1, -1, 4)).reshape(n, GRID, GRID, 4)
    cx, cy, r, s = chosen.unbind(-1)
    a = torch.stack(
        (
            torch.exp(-10 * d),
            (cx - axis) / NORMAL,
            (cy - axis[:, None]) / NORMAL,
            (r.clamp_min(0.001) / NORMAL).log(),
            (s.clamp_min(0.001) / NORMAL).log(),
        ),
        1,
    )
    return a.masked_fill((d >= 0.32**2)[:, None], 0.0)


def window(count, device):
    mask = torch.ones((count, GRID, GRID), device=device)
    mask[: count - SIMULATED].zero_()
    mask[: count - SIMULATED, HALO:-HALO, HALO:-HALO] = 1.0
    return mask


def objective(out, y, mask):
    # Ignore the real-view halo in both terms. Use the original loss
    # exactly when all supervised pixels are active.
    p = out[:, 0]
    prob = y[:, 0]
    heat = F.binary_cross_entropy_with_logits(p, prob, reduction="none")
    weight = torch.where(prob > 0, 2.0, 0.38 + 2 * p.detach().sigmoid().square())
    delta = F.smooth_l1_loss(out[:, 1:], y[:, 1:], beta=0.09, reduction="none").sum(1)
    region = prob * mask
    return (mask * weight * heat).sum() / mask.sum() + 0.7 * (
        delta * region
    ).sum() / region.sum().clamp_min(1)


class Views:
    def __init__(self, arrays, device):
        self.states = {k: torch.from_numpy(x).to(device) for k, x in arrays.items()}
        self.plane = square(device)
        self.mask = window(REAL + SIMULATED, device)
        self.axis = (torch.arange(GRID, device=device, dtype=torch.float32) + 0.5) * STEP
        self.noise = torch.Generator(device=device).manual_seed(SEED)

    @torch.no_grad()
    def draw(self, i):
        s = self.states
        ix = s["anchor"][i]
        p = pull(torch.index_select(s["pages"], 0, ix).float() / 255, s["backward"][i], self.plane)
        b = push(s["boxes"][ix], s["forward"][i])
        y = target(b, self.axis)
        gain, sigma = s["levels"][i].view(REAL, 2, 1, 1, 1).unbind(1)
        z = torch.randn(p.shape, device=p.device, generator=self.noise)
        p = (p * gain + z * sigma).clamp_(0.0, 1.0)
        ids = s["replay"][i]
        x = torch.cat((p, s["replay_images"][ids, None].float() / 255), 0)
        return x, torch.cat((y, s["replay_targets"][ids]), 0)


def rate(step):
    if step <= 128:
        return 0.0004 * step / 128
    return 0.0004 * (0.05 + 0.475 * (1 + math.cos(math.pi * (step - 128) / (STEPS - 128))))


def run(pin):
    start = time.perf_counter()
    cg = limits()
    assert __debug__ and int((cg / "memory.max").read_text()) <= 12 * 2**30
    assert not FIT.exists() and all(not model_file(j).exists() for j in AT)
    program = files()
    spec, arrays = src.restore(pin)
    assert spec["steps"] == STEPS and spec["source"]["original"] == sha(PARENT)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(SEED)
    with job(0.64) as gpu:
        device = gpu.device
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        learner = CellVotes()
        learner.load_state_dict(load_file(PARENT))
        learner.to(device, memory_format=torch.channels_last)
        n = sum(p.numel() for p in learner.parameters())
        assert n == 106917
        trainer = Views(arrays, device)
        del arrays
        opt = torch.optim.AdamW(learner.parameters(), lr=rate(1), weight_decay=0.01, fused=True)
        acc = torch.zeros(4, device=device, dtype=torch.float64)
        history = []
        for j in range(1, STEPS + 1):
            x, y = trainer.draw(j - 1)
            opt.param_groups[0]["lr"] = rate(j)
            opt.zero_grad(set_to_none=True)
            out = learner(x.contiguous(memory_format=torch.channels_last))
            loss = objective(out, y, trainer.mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(j)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(learner.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            acc += torch.stack(
                (loss.detach(), norm, (trainer.mask * y[:, 0]).sum(), (norm > 2).float())
            ).double()
            if j % 256 == 0:
                a, b, c, d = (acc / 256).tolist()
                history.append(
                    dict(
                        update=j,
                        loss=a,
                        gradient=b,
                        target_mass=c,
                        clipped=d,
                        lr=rate(j),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(
                    "fit", j, round(a, 6), round(b, 6), round(time.perf_counter() - start, 2), flush=True
                )
                acc.zero_()
            if j in AT:
                state = {k: v.detach().cpu().contiguous() for k, v in learner.state_dict().items()}
                assert all(torch.isfinite(v).all() for v in state.values())
                save_file(state, model_file(j))
                restored = load_file(model_file(j))
                assert set(state) == set(restored) and all(
                    torch.equal(state[k], restored[k]) for k in state
                )
        used = resources(gpu, cg, start)
        assert torch.cuda.max_memory_allocated() < 16 * 2**30 and used["swap"] == 0
        assert files() == program and sha(src.INDEX) == pin
        write(
            FIT,
            dict(
                views=pin,
                files=program,
                seed=SEED,
                updates=STEPS,
                states={str(j): sha(model_file(j)) for j in (0, *AT)},
                records=history,
                parameters=n,
                data_bytes=model_file(STEPS).stat().st_size,
                positions=STEPS * (REAL * (GRID - 2 * HALO) ** 2 + SIMULATED * GRID**2),
                precision="fp32",
                resources=used,
            ),
        )
        verify(sha(FIT))
        print("sealed", sha(FIT), used, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
