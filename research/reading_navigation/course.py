"""Joint passage and copied interval likelihood on four-choice reading lessons."""

import math
import numpy as np
import torch
from equisymbol.reading_on import canvas as cv, navigation as nav
from research.reading_on import course as old
from . import lessons, study as s
from .study import o


BATCH = 12
EPOCHS = 2
PRE = "f4e9f1670da905326eb02a876eb19359cc4e9f45a744bac238faa1787c0ac606"
SOURCES = [
    s.R / "course.py",
    s.R / "lessons.py",
    s.R / "passages.py",
    o.S / "navigation.py",
    o.path("preflight"),
    o.R / "course.py",
    o.s.R / "study.py",
    o.R / "origin.py",
    "research/train_stream_corpus.py",
    "research/named_drawings/study.py",
    *old.SOURCES,
]


def table(data, name, mmap=False):
    return np.load(
        s.file(data, name + ".npy"), allow_pickle=False, mmap_mode="r" if mmap else None
    )


def base(device="cuda"):
    data = o.read("roster", s.ROSTER)
    pre = o.read("preflight", PRE)
    bank = old.classroom(data, pre, device)
    assert len(bank.reader.language.reader.body) == 11
    return bank


def state(data, room):
    tiles = table(data, "paint")
    n = data["old"]
    assert len(tiles) == data["bank"] and np.array_equal(room.table, tiles[:n])
    # Training-only alphabet extension. The indicator itself is never embedded.
    v = cv.features(room.reader, tiles[n:])
    basis = torch.cat((room.basis, v), dim=0).float().detach()
    assert basis.shape == (len(tiles) + 1, nav.WIDTH) and torch.isfinite(basis).all()
    return basis


def model(room):
    torch.manual_seed(s.SEED)
    net = nav.Navigator(room.reader.language).to(room.device)
    orthogonal = [p for p in net.parameters() if p.requires_grad]
    assert all(not p.requires_grad for p in room.reader.optical.parameters())
    cost = dict(
        total=sum(p.numel() for p in net.parameters())
        + sum(p.numel() for p in room.reader.optical.parameters()),
        basis_rows=len(room.basis) - 1,
        direction_buffers=sum(b.numel() for b in room.reader.buffers()),
        adapted=sum(p.numel() for p in orthogonal),
        extra=sum(
            p.numel()
            for k, p in net.named_parameters()
            if not k.startswith("language.")
        ),
        tensors=len(orthogonal),
    )
    return net, cost


def sets(teacher, epoch):
    """Shuffle whole questions, bucket by maximum printed width, then shuffle buckets."""
    seed = s.SEED + epoch
    rng = np.random.default_rng(seed)
    lengths = np.count_nonzero(teacher["q"], axis=1) + np.count_nonzero(
        teacher["x"], axis=2
    ).max(1)
    ids = rng.permutation(len(teacher))
    ordered = ids[np.argsort(lengths[ids] // 24, kind="stable")]
    result = [ordered[k : k + BATCH] for k in range(0, len(ordered), BATCH)]
    rng.shuffle(result)
    assert np.array_equal(np.sort(np.concatenate(result)), np.arange(len(teacher)))
    return result


def transfer(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True)


def assemble(table, ids, device):
    """The network receives the same fields on a real forward or a supervised one."""
    rows = table[ids]
    b = len(rows)
    q, y, lines = rows["q"], rows["y"], rows["x"]
    ny = np.count_nonzero(y, axis=1)
    nq = np.count_nonzero(q, axis=1)
    npages = np.count_nonzero(lines, axis=2)
    exists = npages > 0
    # A dummy slot uses an intact legal page. Its window log mass is minus infinity.
    if not exists.all():
        lines[~exists] = lines[np.nonzero(~exists)[0], 0]
        npages[~exists] = npages[np.nonzero(~exists)[0], 0]
    totals = nq[:, None] + npages + 3
    width = int(totals.max() + 7) // 8 * 8
    columns = int(npages.max())
    x = np.zeros((b, lessons.GROUP, width), np.int64)
    x[:, :, 1 : 1 + min(80, width - 1)] = q[:, None, : width - 1]
    for i, start in enumerate(nq + 2):
        remain = min(width - start, lines.shape[2])
        x[i, :, start : start + remain] = lines[i, :, :remain]
    x = x.reshape(len(totals) * lessons.GROUP, width)
    hit = np.unpackbits(rows["starts"], axis=2, bitorder="little")[
        :, :, :columns
    ].astype(bool)
    sequence = [
        x,
        totals.reshape(-1),
        nq.repeat(lessons.GROUP),
        y.astype(np.int64),
        ny,
        hit,
        rows["recall"],
        exists,
        npages,
    ]
    return (columns, *(transfer(a, device) for a in sequence))


def score(net, basis, mean, batch, variant):
    columns, x, n, q, y, ny, hits, overlap, valid, sizes = batch
    b, g = valid.shape
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        value, start, end, latent = net(basis, x, n, q, columns)
    packed = value.view(b, g)
    spans = nav.energy(
        start.view(b, g, columns), end.view(b, g, columns), net.length, sizes
    )
    direction = basis[y].sum(1) / ny[:, None] - mean
    alpha = {"control": 0.0, "predict": 0.25}[variant]
    loss, values = nav.objective(
        packed, spans, latent.view(b, g, -1), direction, ny, hits, overlap, valid, alpha
    )
    return loss, values, nav.pool(packed, valid), spans


def schedule(i, steps):
    warm = max(1, int(0.06 * steps))
    progress = max((i - warm) / (steps - warm), 0.0)
    return i / warm if i <= warm else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def adam(net):
    weights = net.adapted()
    groups = [
        [v for k, v in weights.items() if k.startswith("language.") == body]
        for body in (True, False)
    ]
    params = [
        dict(params=p, lr=rate, peak=rate) for p, rate in zip(groups, (2e-5, 2e-4))
    ]
    return torch.optim.AdamW(params, weight_decay=0.01, fused=True)


def limit(board):
    assert board["allocated"] < 23.5 * (1 << 30)
    return board
