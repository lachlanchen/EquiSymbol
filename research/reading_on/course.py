"""A common two-pass course of visual, source-first reading and free writing."""

from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
import torch

from equisymbol.reading_on import canvas as cv, model as m
from . import study as o
from .study import c, s, u

BATCH = 48
EPOCHS = 2
LEARN = 0.00032
RATE = 0.035
SEED = o.SEED
SOURCES = (
    o.R / "course.py",
    *(
        o.S / (name + ".py")
        for name in ("__init__", "model", "canvas", "filter", "lanes")
    ),
    *(
        s.S / (name + ".py")
        for name in ("answer", "eye", "context", "interval", "camera")
    ),
    s.file("scan"),
    u.path("transfer"),
    o.path("roster"),
    o.path("proof"),
    "research/formal/ReadingOn.lean",
)


def array(pack, name):
    return np.load(o.file(pack, name + ".npy"), allow_pickle=False)


def weight_hash(net, shared=False):
    h = sha256()
    for k, v in net.state_dict().items():
        if shared and k.startswith("draw."):
            continue
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def open_base(roster, device="cuda"):
    lang, eye = o.bank_state()
    reader = cv.answer.Model.restore(eye, c.sha(eye), lang, c.sha(lang), device)
    table, columns = (array(roster, k) for k in ("tiles", "columns"))
    assert table.shape == (roster["bank"], 128)
    return reader, table, columns


def classroom(roster, pre, device="cuda"):
    reader, table, columns = open_base(roster, device)
    new = torch.from_numpy(array(pre, "additional"))
    room = cv.Room.make(reader, table, columns, new)
    assert c.digest(room.basis.cpu().numpy().tobytes()) == pre["basis"]
    return room


def exposures(rows, small):
    return np.repeat(
        np.arange(len(rows), dtype="<i4"), np.where(rows[:, 4] == small, 8, 1)
    )


def groups(rows, ids, seed, batch=BATCH):
    """Randomize examples within short length buckets, then randomize batch order."""
    rng = np.random.default_rng(seed)
    n = rows[:, 1] + rows[:, 2] + 3
    tag = ((n + 31) // 32) * 16 + ((rows[:, 3] + 8) // 8)
    draw = rng.permutation(ids)
    draw = draw[np.argsort(tag[draw], kind="stable")]
    blocks = [draw[x : x + batch] for x in range(0, len(draw), batch)]
    return [blocks[i] for i in rng.permutation(len(blocks))]


def pack(values, batch):
    """Vectorized gather. Observations store Q P Y, the network uses 0 Q 0 P 0."""
    offset, p, q, y = batch[:, :4].T.astype("int64")
    n = p + q + 3
    j = np.arange((n.max() + 7) // 8 * 8)[None, :]
    skip = q[:, None] + 1
    active = (j > 0) & (j != skip) & (j < n[:, None] - 1)
    srcidx = offset[:, None] + j - 1 - (j > skip)
    word = values[np.where(active, srcidx, 0)]
    x = np.where(active, word, 0).astype("int64")
    j = np.arange(min(m.LIMIT + 1, (y.max() + 8) // 8 * 8))[None, :]
    targetidx = (offset + q + p)[:, None] + j
    out = values[np.where(j < y[:, None], targetidx, 0)]
    target = np.where(j < y[:, None], out, 0).astype("int64")
    return x, n, q, target, j <= y[:, None]


@dataclass
class Lessons:
    cells: np.ndarray
    rows: np.ndarray
    ids: np.ndarray
    sizes: dict
    decisions: int
    initial_bias: torch.Tensor

    @classmethod
    def get(cls, roster):
        v = array(roster, "values")
        rows = array(roster, "rows")
        small = roster["sources"]["small"]
        assert v.shape == (roster["symbols"],) and rows.shape == (roster["n"], 6)
        assert 0 < v.min() <= v.max() <= roster["bank"]
        assert np.all(rows[:, 1:4] > 0) and rows[:, 3].max() <= m.LIMIT
        assert rows[:, 1:3].sum(1).max() <= 509
        ends = rows[:, 0] + rows[:, 1:4].sum(1)
        assert (
            rows[0, 0] == 0
            and ends[-1] == len(v)
            and np.array_equal(ends[:-1], rows[1:, 0])
        )
        ids = exposures(rows, small)
        assert len(ids) == roster["schedule"]
        sizes = {
            k: int((rows[ids, 4] == i).sum()) for k, i in roster["sources"].items()
        }
        assert sum(sizes.values()) == len(ids)
        freq = np.zeros(roster["bank"] + 1, np.int64)
        for b in range(0, len(ids), 4096):
            r = rows[ids[b : b + 4096]]
            j = np.arange(r[:, 3].max())[None, :]
            index = r[:, :3].sum(1)[:, None] + j
            glyphs = v[index[j < r[:, 3, None]]]
            freq += np.bincount(glyphs, minlength=len(freq))
        assert not freq[0]
        freq[0] = len(ids)
        decisions = int(freq.sum())
        assert decisions == len(ids) + int(rows[ids, 3].sum())
        logits = np.log(freq + 0.5)
        return cls(
            v,
            rows,
            ids,
            sizes,
            decisions,
            torch.from_numpy((logits - logits.mean()).astype("float32")),
        )

    def batch(self, ix, device):
        return tuple(
            torch.from_numpy(t).to(device, non_blocking=True)
            for t in pack(self.cells, self.rows[ix])
        )

    def plan(self):
        return [groups(self.rows, self.ids, SEED + j) for j in range(EPOCHS)]

    def create(self, arm, device):
        torch.manual_seed(SEED)
        net = m.Writer(len(self.initial_bias), arm)
        with torch.no_grad():
            net.draw.bias.copy_(self.initial_bias)
        return net.to(device)


def dimensions(net, reader):
    n = sum(p.numel() for p in net.parameters())
    d = sum(p.numel() for p in net.draw.parameters())
    r = sum(p.numel() for p in reader.state_dict().values())
    return dict(
        writer=n,
        draw=d,
        free=n - d,
        reader=r,
        full=n + r,
        dense=net.size * (m.D + 1),
        sites=net.size,
    )


def lr(k, steps):
    warm = max(1, math.ceil(steps * 0.05))
    if k < warm:
        return LEARN * (k + 1) / warm
    q = (1 + math.cos(math.pi * (k - warm) / max(1, steps - warm - 1))) * 0.5
    return LEARN * (RATE + (1 - RATE) * q)
