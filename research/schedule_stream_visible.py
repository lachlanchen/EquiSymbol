"""Logical updates shared between single-board accumulation and data parallelism."""

from __future__ import annotations

from typing import NamedTuple
from dataclasses import dataclass
import numpy as np
from research import stream_visual_dialogue as data
from research import stream_reply_illustrations as books
from research import stream_reply_spans as plan
from research import stream_visible_training as learn
from research.stream_legend import read, sha

DESIGN = data.PUBLIC / "design.md"
POLICY = "0fd8561a0bb1869288add766f3f6a7908fcf3f8df1bedfea8079a042f09c327c"
ACTIONS = "83a305a8b17b8f94722c1e4aa710606783bfc26981f9e2546c660fedf826db65"
CARD = data.PUBLIC / "batches.json"
TABLE = data.HERE / "batches"
SOURCES = (*data.original.SETS, "illustrated")
BOOST = {
    "spans": 3,
    "shelf": 1,
    "passage": 1,
    "pictures": 1,
    "transducer": 4,
    "scholar": 1,
    "illustrated": 7,
}
STAGES = ("all", "review", "all", "review", "all")
SECONDS = 7.5 * 3600
SEED = learn.SEED
S = np.array(
    (
        32,
        64,
        96,
        128,
        160,
        192,
        256,
        320,
        384,
        512,
        640,
        768,
        896,
        1024,
        1280,
        1536,
        1792,
        2048,
        2304,
        2560,
        3072,
        3584,
        4096,
    )
)
T = np.array(
    (
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        64,
        80,
        96,
        128,
        160,
        192,
        256,
        320,
        384,
        512,
        640,
        768,
        896,
        1024,
        1280,
        1536,
        1792,
        2048,
    )
)
ROW = np.dtype(
    [
        ("p", "<u4"),
        ("n", "<u2"),
        ("s", "<u2"),
        ("t", "<u2"),
        ("method", "<u2"),
        ("active", "<u4"),
        ("inputs", "<u4"),
        ("outputs", "<u4"),
    ]
)
MONITOR = 128


class Sheet(NamedTuple):
    source: np.ndarray
    output: np.ndarray
    length: np.ndarray
    kind: np.ndarray

    def __len__(self):
        return len(self.kind)

    def groups(self):
        if not all(0 < int(x.min()) for x in (self.source, self.length, self.output)):
            raise ValueError("Incomplete request or reply")
        s, t = np.searchsorted(S, self.source), np.searchsorted(T, self.length)
        return np.where((s < len(S)) & (t < len(T)), s * len(T) + t, -1).astype("<i2")

    def amounts(self, indices):
        return dict(
            requests=len(indices),
            inputs=int(self.source[indices].sum()),
            outputs=int(self.output[indices].sum()),
            actions=int(self.length[indices].sum()),
        )


def sheet(which, metadata):
    a = np.load(data.HERE / (which + ".npy"), mmap_mode="r", allow_pickle=False)
    points = np.load(plan.HERE / (which + ".npy"), mmap_mode="r", allow_pickle=False)
    if len(a) != len(points):
        raise ValueError("Need one count per request")
    table = data.original.rows(which, metadata)
    mapping = np.array([SOURCES.index(q["task"].split("/")[0]) for q in metadata["sources"]], dtype="u1")
    part = mapping[table["file"][a["row"]]]
    q = Sheet(a["s"], a["t"], points, part)
    if which == "dev":
        return q
    if which != "fit":
        raise ValueError("Only training and development are used")
    v = np.load(books.HERE / "lengths.npy", allow_pickle=False)
    return Sheet(
        *(
            np.concatenate([a, b])
            for a, b in zip(q, (*v.T, np.full(len(v), len(SOURCES) - 1, "u1")), strict=True)
        )
    )


def capacity(s, t):
    """Rows per physical half, with a separate bound for the conditional pointers."""
    return max(1, min(512, 65536 // (s + t), 19200 // (s // 4 + t), 14336 // t, 8388608 // (s * t)))


def picks(c, layer, groups, rng):
    eligible = groups >= 0
    if layer == "dev":
        selected = []
        for j, k in enumerate(SOURCES[:-1]):
            ids = np.flatnonzero(eligible & (c.kind == j))
            if not len(ids):
                raise ValueError("Missing validation collection " + k)
            selected.append(rng.choice(ids, size=min(MONITOR, len(ids)), replace=False))
        values = np.concatenate(selected).astype("<u4")
    elif layer == "all":
        values = np.flatnonzero(eligible).astype("<u4")
    elif layer == "review":
        weights = np.array([BOOST.get(name, 0) for name in SOURCES], dtype="u1")
        values = np.repeat(np.arange(len(c), dtype="<u4"), weights[c.kind] * eligible)
    else:
        raise ValueError(layer)
    rng.shuffle(values)
    return values


@dataclass
class Schedule:
    rows: np.ndarray
    batch: np.ndarray

    def __post_init__(self):
        if (
            self.rows.dtype != "<u4"
            or self.batch.dtype != ROW
            or self.rows.ndim != 1
            or self.batch.ndim != 1
            or not len(self.batch)
        ):
            raise ValueError("Need a nonempty plan and complete row references")

    def describe(self):
        x = self.batch
        n = x["n"].astype("int64")
        physical = n + (n & 1)
        return dict(
            updates=len(x),
            requests=int(n.sum()),
            padding_rows=int(physical.sum() - n.sum()),
            inputs=int(x["inputs"].sum()),
            outputs=int(x["outputs"].sum()),
            actions=int(x["active"].sum()),
            input_capacity=int((physical * x["s"]).sum()),
            action_capacity=int((physical * x["t"]).sum()),
        )

    def subset(self, order):
        return Schedule(self.rows, self.batch[order])

    def half(self, k: int, lane: int):
        y = self.batch[k]
        p, n = int(y["p"]), int(y["n"])
        if lane not in (0, 1):
            raise ValueError("There are only two logical halves")
        half = (n + 1) // 2
        ids = self.rows[p + lane * half : p + min(n, half * (lane + 1))]
        ghost = len(ids) < half
        if ghost:
            ids = np.concatenate([ids, self.rows[p : p + 1]])
        return ids, ghost


def build(c, method, sequence):
    rng = np.random.default_rng(SEED + sequence)
    group = c.groups()
    ids = picks(c, method, group, rng)
    keys = group[ids] + (c.kind[ids] == len(SOURCES) - 1).astype("<i2") * (len(S) * len(T))
    order = np.argsort(keys, kind="stable")
    ids = ids[order]
    keys = keys[order]
    edges = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, len(ids)]
    blocks = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        num = int(keys[a])
        j, slot = divmod(num, len(S) * len(T))
        si, ti = divmod(slot, len(T))
        s, t = int(S[si]), int(T[ti])
        m = capacity(s, t) * 2
        pos = np.arange(0, b - a, m)
        r = np.zeros(len(pos), ROW)
        r["p"] = pos + a
        r["n"] = np.minimum(b - a - pos, m)
        r["s"], r["t"], r["method"] = s, t, j
        here = ids[a:b]
        for field, val in (("active", c.length), ("inputs", c.source), ("outputs", c.output)):
            r[field] = np.add.reduceat(val[here], pos, dtype=np.uint32)
        if c.source[here].max() > s or c.length[here].max() > t or int(r["active"].min()) < 1:
            raise ArithmeticError("Clipped response")
        blocks.append(r)
    batch = np.concatenate(blocks)
    rng.shuffle(batch)
    if int(batch["n"].sum()) != len(ids):
        raise ArithmeticError("Incorrect request count")
    return Schedule(ids, batch)


def merge(plans):
    frames = []
    row = []
    n = 0
    for p in plans:
        x = p.batch.copy()
        x["p"] += n
        frames.append(x)
        row.append(p.rows)
        n += len(p.rows)
    if not 0 < n < 2**32:
        raise OverflowError("Logical plan is too large")
    batch = np.concatenate(frames)
    np.random.default_rng(SEED + 999).shuffle(batch)
    return Schedule(np.concatenate(row), batch)


def select(stages, seconds):
    # Cost is frozen by the distributed probe, with no validation outcome.
    if not seconds or len(stages) != len(seconds) or not all(np.isfinite(s) and s > 0 for s in seconds):
        raise ValueError("Measure each logical stage")
    scores = np.array([len(item.batch) * s for item, s in zip(stages, seconds, strict=True)])
    n = int((scores.cumsum() <= SECONDS).sum())
    if not n:
        m = int(SECONDS // seconds[0])
        if not m:
            raise ValueError("Cannot start one update")
        chosen = stages[0].subset(slice(0, m))
        duration = m * seconds[0]
    else:
        chosen = merge(stages[:n])
        duration = float(scores[:n].sum())
    return chosen, dict(stages=n, projected=scores.tolist(), seconds=duration, **chosen.describe())


def seal(pin):
    if not __debug__ or sha(DESIGN) != POLICY or sha(CARD) != pin:
        raise ValueError("Use a verified schedule")
    p = read(CARD)
    for key, value in p["bindings"].items():
        if sha(key) != value:
            raise ValueError("Changed plan source " + key)
    for key, value in p["files"].items():
        if sha(TABLE / key) != value:
            raise ValueError("Damaged plan " + key)
    if p["design"] != POLICY or p["ordinary"] != ACTIONS:
        raise ValueError("Different admission")
    books.certify(p["illustrated"])
    plan.certify(ACTIONS)
    return p


def load_table(root, tag):
    return Schedule(
        *(
            np.load(root / (str(tag) + "-" + k + ".npy"), mmap_mode="r", allow_pickle=False)
            for k in ("rows", "batch")
        )
    )


def stages():
    return [load_table(TABLE, k) for k in range(len(STAGES))]


class Archive:
    def __init__(self):
        layout = data.checked(plan.INDEX)
        meta = data.strict()
        content = np.empty(layout["fit"]["storage"], dtype="<u2")
        offset = 0
        for source in meta["sources"]:
            text = data.original.symbols(source)
            content[offset : offset + len(text)] = text
            offset += len(text)
        if offset != len(content) or len(content) != layout["dev"]["storage"]:
            raise ValueError("Incorrect symbol storage")
        self.reader = plan.ProgramReader(content, plan.alphabet()[1])
        self.pages = {
            p: np.load(data.HERE / (p + ".npy"), allow_pickle=False, mmap_mode="r")
            for p in ("fit", "dev")
        }
        self.base = len(self.pages["fit"])
        self.picture, self.illustrations, _ = books.load()

    def pack(self, schedule, k, lane, split="fit"):
        ids, ghost = schedule.half(k, lane)
        t = schedule.batch[k]
        s, total = int(t["s"]), int(t["t"])
        if t["method"]:
            if split != "fit" or ids.min() < self.base:
                raise ValueError("Invalid illustrated address")
            x, y = self.picture.pack(self.illustrations[ids - self.base], s, total)
        else:
            x, y = self.reader.pack(self.pages[split][ids], s, total)
        if ghost:
            y[-1] = [plan.IGNORE, 0, 0, 0]
        return x, y
