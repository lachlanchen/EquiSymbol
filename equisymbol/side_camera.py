"""Keep the optical segmentation and the original ink when interpreting a line."""

from collections import Counter
from time import perf_counter
import numpy as np
import torch
from . import chain_camera as chain
from . import reading_chain as old
from . import visual_grid as grid
from .side_predictor import N, T
from .chain_camera import pc

UNIT = 4096
LIMIT = UNIT * 6
MODES = ("forward", "counts", "dense", "product")


class Counts:
    def __init__(self, un, bi, hole):
        assert un.shape == (N,) and bi.shape == (N, N)
        assert min(un.min(), bi.min()) >= 0
        assert not un[hole] and not bi[hole].any() and not bi[:, hole].any()
        self.hole = hole
        u = un.astype(np.float64) + 1
        u[hole] = 0
        self.base = u / u.sum()
        self.bi = np.asarray(bi, dtype=np.int32)
        self.back = np.ascontiguousarray(self.bi.T)
        self.left = self.bi.sum(1, dtype=np.int64)
        self.right = self.back.sum(1, dtype=np.int64)

    def logits(self, words):
        p = np.pad(np.asarray(words, dtype=np.int64), 1, constant_values=self.hole)
        a, b = p[:-2], p[2:]
        x = (self.bi[a] + 64 * self.base) / (self.left[a, None] + 64)
        y = (self.back[b] + 64 * self.base) / (self.right[b, None] + 64)
        valid = self.base.copy()
        x[:, self.hole] = y[:, self.hole] = valid[self.hole] = 1
        z = np.log(x) + np.log(y) - np.log(valid)
        z[:, self.hole] = -np.inf
        return z


def deficits(axes, source):
    # Compute both coordinate losses in the optical network's precision.
    for labels, field in zip(np.divmod(source, grid.COLS), axes, strict=True):
        top = field[np.arange(len(source)), labels, None]
        yield np.rint(np.clip(top - field, 0, 7) * UNIT).astype(np.int32)


def choose(source, axes, logits, hole, stats=None):
    """All candidate coordinates with a recoverable loss. Ties prefer the old site."""
    assert logits.shape == (len(source), N)
    assert np.all(np.isneginf(logits[:, hole]))
    a, b = deficits(axes, source)
    hi = logits.max(1)
    assert np.isfinite(hi).all()
    result = source.copy()
    kept = 0
    for i, at in enumerate(source):
        u = np.flatnonzero(a[i] <= LIMIT)
        v = np.flatnonzero(b[i] <= LIMIT)
        cols = (u[:, None] * grid.COLS + v).ravel()
        cost = (a[i, u, None] + b[i, v]).ravel()
        valid = (cols != hole) & (cost <= LIMIT)
        cols = cols[valid]
        kept += len(cols)
        evidence = np.rint(np.minimum(6.0, hi[i] - logits[i, cols]) * UNIT).astype(
            np.int32
        )
        combined = evidence + cost[valid]
        j = combined.argmin()
        if combined[j] < combined[np.searchsorted(cols, at)]:
            result[i] = cols[j]
    if stats is not None:
        stats["survivors"] += kept
        stats["sites"] += len(source)
        stats["moves"] += int((result != source).sum())
    return result


@torch.inference_mode()
def repair(labels, axes, hole, decoders, stats=None, audit=None):
    """Compute features outside the chosen site once. Never feed an edit back."""
    valid = (labels >= grid.EXT) & (labels != hole)
    gap = hole - grid.EXT
    out = {k: labels.copy() for k in decoders}
    for start in range(0, len(labels), T):
        selected = np.flatnonzero(valid[start : start + T])
        if not len(selected):
            continue
        words = np.where(
            valid[start : start + T], labels[start : start + T] - grid.EXT, gap
        )
        loc = selected + start
        active = words[selected]
        fields = [x[loc] for x in axes]
        for k, reader in decoders.items():
            tic = perf_counter()
            if reader.hole != gap:
                raise ValueError("Incompatible optical grid")
            if k == "counts":
                z = reader.logits(words)[selected]
            else:
                z = reader(torch.from_numpy(words)[None])[0].numpy()[selected]
            level = Counter()
            best = choose(active, fields, z, gap, level)
            out[k][loc] = best + grid.EXT
            if stats is not None:
                stats[k + "_s"] += perf_counter() - tic
                for key, v in level.items():
                    stats[k + "_" + key] += v
            if audit is not None:
                audit(k, active, fields, z, gap, best)
    return out


class Camera(chain.Camera):
    def __init__(self, camera, links, decoders, mode):
        super().__init__(camera, links)
        if (
            mode not in MODES
            or not set(decoders).issubset(MODES[1:])
            or (mode != "forward" and mode not in decoders)
        ):
            raise ValueError("Missing predictor")
        self.decoders = decoders
        self.mode = mode

    def analyze(self, path, axes, modes, stats):
        labels, fields = chain.segments(path, axes)
        out = repair(
            labels,
            fields,
            self.hole,
            {k: v for k, v in self.decoders.items() if k in modes},
            stats,
        )
        if "forward" in modes:
            tic = perf_counter()
            out.update(
                old.read_line(
                    labels,
                    *fields,
                    grid.EXT,
                    self.hole,
                    self.links,
                    ("forward",),
                    stats,
                )
            )
            stats["forward_s"] += perf_counter() - tic
        return out

    def variants(self, images, modes=MODES, stats=None):
        if (
            not modes
            or set(modes) - set(self.decoders) - {"forward"}
            or len(set(modes)) != len(modes)
        ):
            raise ValueError("Unknown or repeated reading order")
        camera = self.camera
        scans = []
        planes = []
        tally = stats if stats is not None else Counter()
        for image in images:
            ink = pc.lc.prepare(image)
            rects = pc.lc.intervals(image)
            if len(planes) + len(rects) > pc.lc.MAX_ROWS:
                raise ValueError("Use fewer text lines")
            refs = []
            for rect in rects:
                x, y, r, b = rect
                plane, w = pc.alphabet.fit_ink(ink[y:b, x:r], limit=pc.alphabet.BOUND)
                refs.append((rect, len(planes), w))
                planes.append(plane)
            scans.append((image, ink, refs))
        paths = self._detect(planes, modes, tally)
        for image, ink, refs in scans:
            lines = {mode: [] for mode in modes}
            try:
                for rect, i, w in refs:
                    path, readings = paths[i]
                    cuts = pc.align(path, rect, w, ink, camera.register_ids)
                    for mode, ids in readings.items():
                        boxes = [
                            (*box[:4], camera.register_ids[int(v)], box[5])
                            for box, v in zip(cuts, ids, strict=True)
                        ]
                        lines[mode].append((rect, boxes))
                out = {}
                for name, rows in lines.items():
                    reading = pc.merge(
                        image, ink, (v for _, v in rows), camera.register, camera.keys
                    )
                    out[name] = pc.lc.Block(reading, None, tuple(rows))
            except ValueError as ex:
                out = {m: pc.lc.Block(None, str(ex), tuple(lines[m])) for m in modes}
            yield out
