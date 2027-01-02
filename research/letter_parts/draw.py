"""Proportional lines from authentic training windows, with a second channel
of balanced character practice. No evaluation glyph files are used."""

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import torch
from torch.nn import functional as F
from equisymbol.letter_parts import alphabet as abc
from . import reserve as r, study as s
from .study import c

STEPS = 16384
BATCH = 64
LENGTH = r.WIDTH
WIDTH = 576
HEIGHT = 32
TILE = (80, 100)
BASELINE = 57
BEARING = 14
SIZE = 44
COLS = 64
DRAWN = tuple(abc.IDS[k] for k in abc.SYMBOLS if k not in abc.HELD)
EXCLUDED = tuple(abc.IDS[k] for k in abc.HELD)
SCHEDULE = (("de", 20), ("es", 20), ("vi", 8))
COVER = BATCH - sum(n for _, n in SCHEDULE)
COURSE = "draws.u16"


def windows(doc):
    """Starts are keyed by training file, original sentence, run and offset."""
    store = {lang: [[], []] for lang, _ in SCHEDULE}
    for record in s.rows(doc, r.COURSE):
        vals = [abc.IDS[v] for v in record["text"]]
        assert len(vals) >= LENGTH and not set(EXCLUDED).intersection(vals)
        tape, where = store[record["lang"]]
        n = len(tape)
        space = abc.IDS[" "]
        where.extend(
            n + i
            for i in range(len(vals) - LENGTH + 1)
            if vals[i] != space and vals[i + LENGTH - 1] != space
        )
        tape.extend(vals)
    for lang, (tape, where) in store.items():
        assert 0 < len(where) <= doc["training"][lang]["windows"]
        yield lang, np.asarray(tape, dtype="<u2"), np.asarray(where, dtype="<i4")


def plan(doc, steps=STEPS):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    source = np.empty((steps, BATCH, LENGTH), dtype="<u2")
    count = {}
    col = 0
    for (lang, tape, idx), (which, n) in zip(windows(doc), SCHEDULE, strict=True):
        assert lang == which
        take = steps * n
        blocks = []
        remaining = take
        while remaining:
            chunk = rng.permutation(idx)[:remaining]
            remaining -= len(chunk)
            blocks.append(chunk)
        positions = np.concatenate(blocks).reshape(steps, n)
        x = tape[positions[:, :, None] + np.arange(LENGTH)]
        source[:, col : col + n] = x
        col += n
        count[lang] = dict(
            qualified=len(idx),
            drawn=take,
            distinct_starts=min(take, len(idx)),
            start_sha256=c.digest(positions.tobytes()),
            letters=frequency(x),
        )
    # Every available nonspace glyph appears once per shuffled cycle before
    # replacing some interior positions by word separators.
    live = [k for k in DRAWN if k != abc.IDS[" "]]
    size = steps * COVER * LENGTH
    mix = np.array(live, dtype="<u2")
    pool = rng.permuted(np.tile(mix, ((size + len(live) - 1) // len(live), 1)), axis=1)
    at = pool.ravel()[:size].reshape(steps, COVER, LENGTH)
    interior = at[:, :, 1:-1]
    blanks = rng.random(interior.shape) < 0.07
    blanks[:, :, 1:] &= ~blanks[:, :, :-1].copy()
    interior[blanks] = abc.IDS[" "]
    source[:, col:] = at
    count["balanced"] = dict(drawn=steps * COVER, letters=frequency(at))
    # One font per complete printed strip.
    faces = rng.integers(len(r.TRAIN), size=(steps, BATCH, 1), dtype="<u2")
    table = np.concatenate((faces, source), axis=-1)
    assert np.all(source[:, :, 0] != abc.IDS[" "]) and np.all(
        source[:, :, -1] != abc.IDS[" "]
    )
    assert all(not (source == k).any() for k in EXCLUDED)
    return table, count


def frequency(codes):
    counts = np.bincount(codes.reshape(-1), minlength=abc.COUNT)
    assert set(np.flatnonzero(counts)) <= set(DRAWN)
    return {abc.SYMBOLS[i - 1]: int(counts[i]) for i in np.flatnonzero(counts)}


def typeface(path):
    """Paint only drawable IDs, including one empty spacing glyph."""
    face = ImageFont.truetype(str(path), SIZE)
    pixels = np.zeros((abc.COUNT, *TILE), dtype=np.uint8)
    metrics = np.zeros((abc.COUNT, 5), dtype=np.float32)
    for i in DRAWN:
        k = abc.SYMBOLS[i - 1]
        canvas = Image.new("L", TILE[::-1], 0)
        draw = ImageDraw.Draw(canvas)
        draw.text((BEARING, BASELINE), k, font=face, fill=255, anchor="ls")
        advance = face.getlength(k)
        if advance <= 0:
            raise ValueError(f"No advance for {i} in {path.name}")
        box = canvas.getbbox()
        if k == " ":
            assert box is None
            box = (BEARING, BASELINE, BEARING, BASELINE)
        if not box or min(box[:2]) <= 0 or box[2] >= TILE[1] or box[3] >= TILE[0]:
            raise ValueError(f"Clipped letter {i}, {box} in {path.name}")
        metrics[i] = [
            advance,
            box[0] - BEARING,
            box[1] - BASELINE,
            box[2] - BEARING,
            box[3] - BASELINE,
        ]
        pixels[i] = np.array(canvas)
    return pixels, metrics


@dataclass
class Tray:
    atlas: torch.Tensor
    metrics: torch.Tensor
    sha: str

    @classmethod
    def make(cls, device):
        ink, metrics = zip(*(typeface(f) for f in r.TRAIN))
        values = np.concatenate(ink)
        stat = np.concatenate(metrics)
        digest = c.digest(values.tobytes() + stat.tobytes())
        h, w = TILE
        rows = (len(values) + COLS - 1) // COLS
        extend = np.zeros((rows * COLS - len(values), h, w), dtype=values.dtype)
        view = (
            np.concatenate([values, extend])
            .reshape(rows, COLS, h, w)
            .transpose(0, 2, 1, 3)
            .reshape(1, 1, rows * h, COLS * w)
        )
        return cls(
            torch.from_numpy(view).to(device=device, dtype=torch.float32),
            torch.from_numpy(stat).to(device),
            digest,
        )

    def samples(self, keys, offset, x, y):
        # Map physical coordinates into the padded atlas. Adjacent ink may
        # cross a bearing. Never sample another cell by crossing its edge.
        local = x - offset + BEARING
        ink_x = local.clamp(1, TILE[1] - 1) + (keys % COLS) * TILE[1]
        ink_y = (y + BASELINE).clamp(1, TILE[0] - 1) + (keys // COLS) * TILE[0]
        base = ink_x
        g = torch.stack(
            [base * 2 / self.atlas.size(-1) - 1, ink_y * 2 / self.atlas.size(-2) - 1],
            -1,
        )
        return F.grid_sample(
            self.atlas.expand(len(g), 1, -1, -1), g, align_corners=False
        )[:, 0]

    def draw(self, rows, step):
        device = rows.device
        b = len(rows)
        font = rows[:, :1]
        keys = font * abc.COUNT + rows[:, 1:]
        rng = torch.Generator(device=device).manual_seed(s.SEED + 3 * step + 13)
        scale, lift, dilate, dist, slant, offset, weight, soft, gain, noise = (
            torch.rand(10, b, 1, device=device, generator=rng).unbind()
        )
        advance, left, top, right, bottom = self.metrics[keys].unbind(-1)
        # A constant shift of advance per line models tracking in print.
        adv = advance + dist * 2.7 - 0.7
        origin = adv.cumsum(1) - adv
        x0 = (origin + left).amin(1, keepdim=True)
        x1 = (origin + right).amax(1, keepdim=True)
        y0 = top.amin(1, keepdim=True)
        y1 = bottom.amax(1, keepdim=True)
        # Height and width are defined by the outermost pixels.
        sy = (23.25 + scale * 5.5) / (y1 - y0)
        sx = torch.minimum(sy * (1.03 + dilate * 0.55), (WIDTH - 24) / (x1 - x0))
        h = HEIGHT / 2 + (lift - 0.5) * 2.1
        w = 7.5 + offset * 6
        xx = torch.arange(WIDTH, device=device)[None, :] + 0.5
        yy = torch.arange(HEIGHT, device=device)[None, :] + 0.5
        y = ((yy - h) / sy + (y0 + y1) * 0.5)[:, :, None]
        x = (xx - w) / sx + x0
        coord = x[:, None, :] + (slant[:, :, None] - 0.5) * 0.32 * y
        # Find the two nearest neighbours in addition to the nominal glyph.
        mid = torch.searchsorted(origin[:, 1:].contiguous(), x.contiguous(), right=True)
        views = []
        for d in (-1, 0, 1):
            at = (mid + d).clamp(0, LENGTH - 1)
            code = keys.gather(1, at)[:, None, :]
            start = origin.gather(1, at)[:, None, :]
            views.append(self.samples(code, start, coord, y))
        v = torch.maximum(torch.maximum(views[0], views[1]), views[2])[:, None]
        amount = (weight[:, :, None, None] - 0.37) * 0.40
        stroke = torch.where(
            amount >= 0, F.max_pool2d(v, 3, 1, 1), -F.max_pool2d(-v, 3, 1, 1)
        )
        v = torch.lerp(v, stroke, amount.abs())
        v = torch.lerp(
            v, F.avg_pool2d(v, 3, 1, 1), soft[:, :, None, None].square() * 0.48
        )
        perturb = torch.randn(v.shape, device=device, generator=rng)
        out = v * (0.78 + 0.51 * gain[:, :, None, None]) + perturb * (
            6 * noise[:, :, None, None]
        )
        return out.round().clamp_(0, 255).byte()[:, 0]
