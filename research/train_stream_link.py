"""Precommit independent paired views of a training character, then fit one small metric."""

from __future__ import annotations

from hashlib import sha256
import math
from time import perf_counter
import sys

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from radial import stream_print_link as metric
from research import enroll_stream_links as reserve, prepare_stream_pages as data
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

SEED = 140731
WIDTH = 256
COUNT = 8192
TEMPERATURE = 0.07
SOURCE = "671d14a4f5bc50cb23d14d79a3dfc1c678e80d3b418d6bbf97ab409c022071af"
ATLAS = "e7015ed425d7379b3bb28eb3db840d8fbae47b0e9a02950a754951062b3edc6b"
REG = reserve.PUBLIC / "training.json"
LESSONS = reserve.PRIVATE / "lessons.u32"
DONE = reserve.PUBLIC / "fit.json"
WEIGHT = reserve.PRIVATE / "link.safetensors"
EXPOSURE = reserve.PUBLIC / "exposure.json"
ORIGINAL = data.DATA / "typed.safetensors"
TAPES = (
    "research/train_stream_link.py",
    "radial/stream_print_link.py",
    "research/prepare_stream_pages.py",
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
    "research/stream_runtime.py",
    "research/emit_stream_inline.py",
)


def bind():
    if (
        not __debug__
        or sha(data.SOURCE) != ATLAS
        or sha(reserve.SCHEDULE) != SOURCE
        or read(reserve.SCHEDULE)["bindings"] != reserve.bindings()
    ):
        raise ValueError("Independent source reservation missing or changed")
    info = read(data.SOURCE)
    files = {str(f): sha(f) for f in (data.LETTERS, data.ATLAS, ORIGINAL)}
    assert all(files[str(f)] == info["bindings"][str(f)] for f in (data.LETTERS, data.ATLAS))
    assert files[str(ORIGINAL)] == info["files"][ORIGINAL.name]
    return dict(
        plan=reserve.PLAN,
        reservation=SOURCE,
        atlas=ATLAS,
        files=files,
        source={p: sha(p) for p in TAPES},
    )


def assignments(alphabet, variants):
    pos = {c: i for i, c in enumerate(alphabet)}
    assert len(pos) == len(alphabet)
    common = [(a, b) for a, b in variants.items() if a in pos and b in pos]
    family = {b: a for a, b in common}
    addresses = [i for i, c in enumerate(alphabet) if c not in family and not c.isspace()]
    assert len(addresses) + len(common) == sum(not c.isspace() for c in alphabet)
    choices = np.arange(len(alphabet), dtype="<i4")
    for a, b in common:
        choices[pos[a]] = pos[b]
    ascii_ids = np.array([pos[chr(i)] for i in range(33, 127)], dtype="<i4")
    rest = np.setdiff1d(np.asarray(addresses, dtype="<i4"), ascii_ids)
    assert len(rest) + len(ascii_ids) == len(addresses)
    return ascii_ids, rest, choices, common


def schedule(alphabet, styles, pictures):
    letters, other, choices, paired = assignments(alphabet, reserve.variants())
    assert styles.shape == (10, len(alphabet)) and styles.min() >= 0 and styles.max() < pictures
    rng = np.random.Generator(np.random.PCG64(SEED))
    course = np.empty((COUNT, WIDTH), "<i4")
    course[:, : len(letters)] = letters
    n = WIDTH - len(letters)
    for rows in course:
        rows[-n:] = rng.choice(other, n, replace=False)
    # Independently draw either member of a pair, a typeface and a nuisance transform.
    dims = (COUNT, 2, WIDTH)
    chosen = np.where(
        rng.integers(0, 2, size=dims, dtype="u1"), course[:, None], choices[course][:, None]
    )
    face = rng.integers(0, 11, size=dims, dtype="u1")
    jitter = rng.choice(np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 3], dtype="u1"), size=dims)
    ids = styles[np.minimum(9, face), chosen] + np.int32(pictures) * jitter.astype(np.int32)
    ids = np.where(face == 10, 4 * pictures + chosen, ids).astype("<u4")
    hits = np.bincount(chosen.flatten(), minlength=len(alphabet))
    assert all(h > 0 or c.isspace() for c, h in zip(alphabet, hits, strict=True))
    exposure = dict(
        views=int(hits.sum()),
        per_type=hits.tolist(),
        characters=sum(not c.isspace() for c in alphabet),
        unit_count=len(letters) + len(other),
        pairs=len(paired),
        examples_of_different_form=int((chosen[:, 0] != chosen[:, 1]).sum()),
        same_picture_address=int((ids[:, 0] == ids[:, 1]).sum()),
        paired_addresses=[[alphabet.index(a), alphabet.index(b)] for a, b in paired],
        faces=[int((face == i).sum()) for i in range(11)],
        nuisance=[int(((face != 10) & (jitter == i)).sum()) for i in range(4)],
    )
    return ids, exposure


def source():
    alphabet = data.LETTERS.read_bytes().decode()
    assert len(alphabet) == 34840
    with safe_open(data.ATLAS, framework="pt", device="cpu") as atlas, safe_open(
        ORIGINAL, framework="pt", device="cpu"
    ) as typed:
        name = typed.get_slice("keys")[: len(alphabet)]
        assert name.tolist() == list(map(ord, alphabet))
        source = atlas.get_slice("frozen")
        forms, rows, width = source.get_shape()
        assert (forms, width) == (4, 384)
        # Ignore all 128 learned features. Only the last 256 visible areas are needed.
        ink = torch.cat(
            [source[:, :, 128:].flatten(0, 1), typed.get_slice("canonical")[: len(alphabet), 128:]],
            dim=0,
        )
        styles = atlas.get_tensor("style").numpy().astype("<i4")
    assert ink.shape == (4 * rows + len(alphabet), 256)
    return alphabet, styles, rows, ink


def prepare(pin):
    start = perf_counter()
    root = cpu()
    if pin != SOURCE or any(p.exists() for p in (EXPOSURE, REG, LESSONS)):
        raise ValueError("Changed source or existing training commitment")
    bound = bind()
    alphabet, styles, rows, x = source()
    order, exposure = schedule(alphabet, styles, rows)
    assert order.min() >= 0 and order.max() < len(x)
    with LESSONS.open("xb") as f:
        f.write(order.tobytes())
    write(EXPOSURE, exposure)
    cost = receipt(root, start)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    write(
        REG,
        dict(
            bindings=bound,
            seed=SEED,
            steps=COUNT,
            temperature=TEMPERATURE,
            examples=COUNT * WIDTH,
            pairs=exposure["pairs"],
            views=exposure["views"],
            distinct_classes=exposure["unit_count"],
            plane=list(x.shape),
            table=sha256(x.contiguous().numpy().tobytes()).hexdigest(),
            comparisons=WIDTH * WIDTH * COUNT,
            program=sha(LESSONS),
            exposure=sha(EXPOSURE),
            cost=cost,
        ),
    )
    print(sha(REG), exposure["pairs"], exposure["examples_of_different_form"], cost)


class Metric(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(256, 64)
        self.code = nn.Linear(64, 64)

    def forward(self, x):
        z = F.normalize(x, dim=-1) * metric.FACTOR
        return F.normalize(self.code(F.silu(self.hidden(z))), dim=-1)


def loss(net, x):
    a, b = net(x)
    target = torch.arange(len(a), device=a.device)
    grid = a @ b.T
    score = grid / TEMPERATURE
    objective = (F.cross_entropy(score, target) + F.cross_entropy(score.T, target)) * 0.5
    both = ((grid.argmax(0) == target) & (grid.argmax(1) == target)).float().mean()
    return objective, both


def rate(i):
    if i <= 256:
        return 0.003 * (i / 256)
    return 0.00010 + 0.00290 * (1 + math.cos((i - 256) * math.pi / (COUNT - 256))) * 0.5


def train(pin):
    start = perf_counter()
    if not __debug__ or sha(REG) != pin or DONE.exists() or WEIGHT.exists():
        raise ValueError("require the committed training program, only once")
    reg = read(REG)
    with job(0.42) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        before = energy(owner.gpus)
        assert reg["bindings"] == bind()
        assert sha(LESSONS) == reg["program"] and sha(EXPOSURE) == reg["exposure"]
        target = owner.device
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(SEED)
        _, _, _, thumbs = source()
        assert reg["table"] == sha256(thumbs.contiguous().numpy().tobytes()).hexdigest()
        images = thumbs.to(target, dtype=torch.float32)
        order = np.fromfile(LESSONS, "<u4").reshape(COUNT, 2, WIDTH)
        ids = torch.from_numpy(order.astype(np.int64)).to(target)
        net = Metric().to(target)
        size = sum(v.numel() for v in net.parameters())
        assert size == metric.PARAMETERS and size + 381666 <= 405661
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, fused=True)
        first = perf_counter()
        bucket = []
        trace = []
        for i, positions in enumerate(ids, 1):
            opt.zero_grad(set_to_none=True)
            x = images[positions]
            opt.param_groups[0]["lr"] = rate(i)
            obj, hit = loss(net, x)
            obj.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            bucket.append(torch.stack([obj.detach(), hit, norm]))
            if i % 256 == 0:
                matrix = torch.stack(bucket).cpu()
                assert matrix.isfinite().all()
                loss_value, paired, grad = matrix.mean(0).tolist()
                trace.append(
                    dict(
                        step=i,
                        nats=loss_value,
                        reciprocal=paired,
                        gradient=grad,
                        rate=rate(i),
                        elapsed=perf_counter() - first,
                    )
                )
                bucket.clear()
                print(i, loss_value, paired, flush=True)
        torch.cuda.synchronize()
        elapsed = perf_counter() - first
        state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
        frozen = metric.Link({k: v.numpy() for k, v in state.items()})
        # Verify the deployment projection on fixed actual teaching pictures.
        a = thumbs[order[0].astype(np.int64).reshape(-1)].float()
        b = frozen.project(a.numpy())
        err = float(np.abs(net.cpu().eval()(a).detach().numpy() - b).max())
        assert err < 2e-5 and len(trace) == 32 and trace[-1]["step"] == COUNT
        save_file(state, str(WEIGHT))
        after = energy(owner.gpus)
        use = resources(start)
        assert (
            use["wall_seconds"] < 1200
            and use["cgroup_peak"] <= 10 * 2**30
            and use["allocated"] <= 12 * 2**30
            and not use["swap"]
        )
        write(
            DONE,
            dict(
                registration=pin,
                file=str(WEIGHT),
                sha256=sha(WEIGHT),
                parameters=size,
                bytes=WEIGHT.stat().st_size,
                thresholds=[metric.MINIMUM, metric.MARGIN],
                temperature=TEMPERATURE,
                seed=SEED,
                steps=COUNT,
                max_cpu_error=err,
                seconds=elapsed,
                energy_mJ=[before, after],
                resources=use,
                history=trace,
            ),
        )
        print(sha(DONE), use)


if __name__ == "__main__":
    {"enroll": prepare, "fit": train}[sys.argv[1]](sys.argv[2])
