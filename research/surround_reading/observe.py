"""One frozen scene view per training photograph. No evaluation answers."""

from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import disk_usage
import sys
from time import perf_counter
import cv2
import numpy as np
import torch

from research.word_binding import observe, source
from research.reading_field import study as gpu
from . import study as s
from .study import c, base, model as m


def owners(rows):
    first = {}
    for j, row in enumerate(rows):
        assert row["ordinal"] == j
        prev = first.setdefault(row["slot"], row)
        assert row["rgb"] == prev["rgb"]
    assert set(first) == set(range(9488)) and len(rows) == 11129
    return [first[i] for i in range(len(first))]


def assemble(folder, net, reps, device, table):
    paths = {k: folder / s.visual(k).name for k in m.ARMS[1:]}
    shape = (len(reps), table.size(1), m.D * 2)
    mem = {
        k: np.lib.format.open_memmap(v, dtype=np.float16, mode="w+", shape=shape)
        for k, v in paths.items()
    }
    assert table.shape[:2] == (len(reps), 96)
    missed = 0
    records = []
    start = perf_counter()
    with ZipFile(base.pages.IMAGES) as photos, torch.inference_mode():
        for off in range(0, len(reps), 16):
            subset = reps[off : off + 16]
            pics = np.stack([m.image(base.pages.member(photos, j)) for j in subset])
            a = table[off : off + len(subset)]
            field = m.grid(net, pics)
            area = m.coverage(a[..., m.prior.VISUAL : m.prior.VISUAL + 4].float())
            missed += int(area.missed.sum().item())
            low, high, scale = m.filters(area.h, area.keep)
            checks = torch.stack(
                (
                    low.sum(-1).sub(1.0).abs().max(),
                    high.sum(-1).abs().max(),
                    (
                        (high.square().sum(-1) + ((high * area.h).sum(-1) - 1).square())
                        - scale.reciprocal()
                    )
                    .abs()
                    .max(),
                )
            )
            records.append(
                torch.cat(
                    (checks, torch.stack((scale.min(), scale.max(), scale.mean())))
                ).tolist()
            )
            for tag, buff in mem.items():
                value = m.project(field, area, tag).half().cpu().numpy()
                if not np.isfinite(value).all():
                    raise ArithmeticError("Unusable field")
                buff[off : off + len(subset)] = value
            if off % 512 == 0:
                print(
                    "scenes",
                    off + len(subset),
                    "seconds",
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    for block in mem.values():
        block.flush()
    stats = np.asarray(records)
    assert stats[:, :3].max() < 1e-4 and stats[:, 3].min() >= 1
    return dict(
        pictures=len(reps),
        sites=shape[0] * shape[1],
        fallback=missed,
        feature_shape=shape,
        max_background_leak=stats[:, 0].max().item(),
        max_contrast_leak=stats[:, 1].max().item(),
        max_risk_error=stats[:, 2].max().item(),
        D_min=stats[:, 3].min().item(),
        D_max=stats[:, 4].max().item(),
        D_mean=stats[:, 5].mean().item(),
        collection_s=perf_counter() - start,
    )


def main(pin, plan, method, proof):
    t = s.start("observe", True)
    if (pin, plan, method, proof) != (s.OBSERVED, s.PROTOCOL, s.METHOD, s.PROOF):
        raise ValueError("Prior releases")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    r, b = base.read("observe", pin)
    rows, _, source_files = source.roster(r["source"])
    reps = owners(rows)
    assert r["summary"]["mean_regions"] == 96 and r["roster"]["photos"] == len(reps)
    scene = np.load(
        c.check(observe.path("scene"), r["arrays"]["scene"]["sha"]), allow_pickle=False
    )
    assert scene.dtype == np.float16 and len(scene) == len(reps)
    if disk_usage(s.W).free < 20 << 30 or any(s.visual(a).exists() for a in m.ARMS[1:]):
        raise RuntimeError("Check storage")
    files = s.bind(s.R / "observe.py") | b | source_files
    cost = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        with gpu.device(cost) as device:
            net = m.load(device)
            device = torch.device(device)
            info = assemble(
                Path(tmp), net, reps, device, torch.from_numpy(scene).to(device)
            )
            info["parameters"] = sum(p.numel() for p in net.parameters())
        assert info["parameters"] == 22056576
        arrays = {}
        for arm in m.ARMS[1:]:
            dest = s.visual(arm)
            (Path(tmp) / dest.name).rename(dest)
            arrays[arm] = dict(sha=c.sha(dest), bytes=dest.stat().st_size)
    s.publish(
        "observe",
        t,
        files,
        prior=pin,
        external=m.FILES,
        scene_revision=m.REVISION,
        roster=r["roster"],
        arrays=arrays,
        field=info,
        gpu=cost,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
