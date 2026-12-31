"""Prepare private lessons with the same optical and physical boundaries as the desk."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from . import phrase_reader as p
from . import paragraph_reader as visual
from . import responsive_page as live
from . import window_reader as w
from .direct_reader import ROOT, digest
from radial.ilm.tokens import lexicon


SOURCE = ROOT / ".local/stream-v1/return-value/cloze.json"
SOURCE_SHA = "6c9b8c73ae7088f931ec5fff1c29795738df4a2359d5085d1970d75e9bf08f37"
VERSION = "EquiSymbol/QuoteCourse/1"


def parent():
    return live.Reader.load(SOURCE, pin=SOURCE_SHA)


def item(root, field):
    if isinstance(field, str) and field.strip():
        return field
    if (
        isinstance(field, list)
        and field
        and all(isinstance(t, int) and not isinstance(t, bool) for t in field)
    ):
        return tuple(field)
    if (
        isinstance(field, dict)
        and set(field) == {"file"}
        and isinstance(field["file"], str)
    ):
        path = Path(field["file"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Use a relative file in the course folder")
        path = (root / path).resolve(strict=True)
        if (
            path.is_relative_to(root)
            and path.is_file()
            and 0 < path.stat().st_size <= 32_000_000
        ):
            if path.suffix.lower() == ".txt":
                return path.read_text("utf-8")
            if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".eqg"):
                return path.read_bytes()
    raise ValueError("Use text, native ids, or a text, picture or EQG file")


def labels(view, examples):
    """Find every matching sequence of proposed marks. No recovery by substring similarity."""
    if not isinstance(examples, list) or not examples:
        raise ValueError("List at least one answer")
    n = len(view.original)
    spans = set()
    known = None
    for y in examples:
        if isinstance(y, str) and y.strip():
            if known is None:
                chars = view.original.stream(0, n, proposed=True).cells
                lookup = lexicon().known
                parts = [lookup(g) for g in chars]
                # None cannot be matched by any text label.
                if any(c is not None and (len(c) != 1 or c == "\x00") for c in parts):
                    raise ValueError("Use physical ranges with ambiguous glyphs")
                known = "".join(c or "\x00" for c in parts)
            if "\x00" in y:
                raise ValueError("NUL is not a word")
            pos = known.find(y)
            while pos >= 0:
                spans.add((pos, pos + len(y)))
                pos = known.find(y, pos + 1)
        elif isinstance(y, dict) and set(y) == {"start", "stop"}:
            a, b = y["start"], y["stop"]
            if (
                not all(isinstance(k, int) and not isinstance(k, bool) for k in (a, b))
                or not 0 <= a < b <= n
            ):
                raise ValueError("Invalid half-open glyph range")
            spans.add((a, b))
        else:
            raise ValueError(
                "Use nonempty literal examples or start and stop addresses"
            )
    return sorted(spans)


def ownership(windows, q):
    """For each global page mark, give (window ID, offset including question)."""
    slots = []
    pos = 0
    for i, part in enumerate(windows):
        if not (part.origin <= pos == part.first < part.stop <= part.end):
            raise ValueError("Windows must partition the page")
        r = np.arange(part.first, part.stop, dtype=np.int32)
        slots.append(np.stack((np.full_like(r, i), q + r - part.origin), axis=1))
        pos = part.stop
    if pos != windows[-1].end:
        raise ValueError("Last window incomplete")
    return np.concatenate(slots)


def locations(view, shapes, device):
    a = ownership(view.windows, len(view.question))
    if len(a) != len(view.original):
        raise ValueError("Window extent differs from original ink")
    pos = torch.as_tensor(a, dtype=torch.long, device=device)
    return (pos[:, 0] * shapes.marks.size(1) + pos[:, 1])[None, :], torch.tensor(
        [len(a)], device=device
    )


class Palette:
    """Intern identical float32 optical states without quantising them."""

    def __init__(self):
        self.slots = {}

    def intern(self, optics):
        data = np.ascontiguousarray(optics.numpy())
        if (
            data.dtype != np.float32
            or data.shape[-1] != 384
            or not np.isfinite(data).all()
        ):
            raise ValueError("Unsupported optical representation")
        keys = np.frombuffer(data, dtype=np.dtype((np.void, 4 * 384)))
        unique, inv = np.unique(keys, return_inverse=True)
        order = []
        for row in unique:
            order.append(self.slots.setdefault(row.tobytes(), len(self.slots)))
        return np.asarray(order, np.int32)[inv].reshape(data.shape[:2])

    def array(self):
        return np.frombuffer(b"".join(self.slots), dtype="<f4").reshape(-1, 384)


@dataclass
class Example:
    words: np.ndarray
    marks: np.ndarray
    ids: np.ndarray
    layout: np.ndarray
    sizes: np.ndarray
    own: np.ndarray
    spans: np.ndarray

    @property
    def shape(self):
        return (*self.words.shape, self.marks.shape[1], len(self.own), len(self.spans))

    @classmethod
    def encode(cls, lens, view, spans, table):
        field = visual.tensors(view, lens.dictionary, [], "cpu")[0]
        own = ownership(view.windows, len(view.question))
        if not spans or len(own) != len(view.original):
            raise ValueError("Empty targets or mismatched evidence")
        return cls(
            field.words.numpy().astype("i4"),
            field.marks.numpy().astype("i4"),
            table.intern(field.optics),
            field.layout.numpy(),
            field.sizes.numpy().astype("i4"),
            own,
            np.array(spans, "i4"),
        )


def save(path, samples, table):
    if not samples:
        raise ValueError("No examples could be read")
    if path.exists():
        raise FileExistsError(path)
    z = {
        "palette": table.array(),
        "shapes": np.asarray([r.shape for r in samples], dtype="i4"),
    }
    for k in Example.__annotations__:
        z[k] = np.concatenate([getattr(v, k).reshape(-1) for v in samples])
    save_file(z, str(path), metadata={"format": VERSION, "source": SOURCE_SHA})
    return digest(path)


def load(path, pin):
    if digest(path) != pin:
        raise ValueError("The stored lessons changed")
    z = load_file(str(path))
    palette = z.pop("palette")
    entries = z.pop("shapes")
    if (
        palette.shape[1] != 384
        or palette.dtype != np.float32
        or set(z) != set(Example.__annotations__)
    ):
        raise ValueError("Invalid course")
    offset = {k: 0 for k in z}

    def take(name, *shape):
        a = offset[name]
        b = a + int(np.prod(shape))
        offset[name] = b
        return z[name][a:b].reshape(shape)

    samples = []
    for spec in entries:
        h, pieces, t, n, c = map(int, spec)
        if not (
            1 <= h <= 16
            and 1 <= n <= w.PAGE
            and 1 <= t <= 960
            and 1 <= pieces <= 1024
            and c > 0
        ):
            raise ValueError("Bad lengths")
        row = Example(
            take("words", h, pieces),
            take("marks", h, t),
            take("ids", h, t),
            take("layout", h, t, 18),
            take("sizes", h, 2),
            take("own", n, 2),
            take("spans", c, 2),
        )
        if not (0 <= row.ids.min() <= row.ids.max() < len(palette)):
            raise ValueError("Invalid optical index")
        if not np.all(
            (row.spans[:, 0] >= 0)
            & (row.spans[:, 1] <= n)
            & (row.spans[:, 0] < row.spans[:, 1])
        ):
            raise ValueError("Invalid target")
        samples.append(row)
    if any(offset[k] != len(z[k]) for k in z):
        raise ValueError("Excess data")
    return samples, palette


def batch(samples, table):
    """Recover each ordinary field exactly, changing only padding and batch offsets."""
    n = len(samples)
    h = sum(s.words.shape[0] for s in samples)
    u, t, m, y = map(max, zip(*(s.shape[1:] for s in samples)))
    words = np.ones((h, u), dtype="i4")
    marks = np.zeros((h, t), dtype="i4")
    ids = np.zeros_like(marks)
    layout = np.zeros((h, t, 18), dtype="f4")
    sizes = np.zeros((h, 2), dtype="i4")
    pos = np.zeros((n, m), dtype="i4")
    lengths = np.zeros(n, dtype="i4")
    spans = np.full((n, y, 2), -1, dtype="i4")
    start = 0
    for i, row in enumerate(samples):
        count, cols, width, leng, a = row.shape
        rows = slice(start, start + count)
        words[rows, :cols] = row.words
        marks[rows, :width] = row.marks
        ids[rows, :width] = row.ids
        layout[rows, :width] = row.layout
        sizes[rows] = row.sizes
        lengths[i] = leng
        pos[i, :leng] = (start + row.own[:, 0]) * t + row.own[:, 1]
        spans[i, :a] = row.spans
        start += count

    def cast(v, dtype=torch.long):
        return torch.from_numpy(v).to(
            dtype=dtype, device=table.device, non_blocking=True
        )

    optics = table.index_select(0, cast(ids.reshape(-1))).view(h, t, 384)
    field = p.Field(
        cast(words), cast(marks), optics, cast(layout, torch.float32), cast(sizes)
    )
    return field, cast(pos), cast(lengths), cast(spans)


def signature(value):
    if isinstance(value, tuple):
        value = json.dumps(value)
    return sha256(
        value if isinstance(value, bytes) else value.encode("utf-8")
    ).hexdigest()


@torch.inference_mode()
def encode(lens, course, out, *, skip_missing=False):
    """Only labelled fields enter the course, which never receives evaluation questions."""
    opened = lru_cache(3)(lens.open)
    ask = lru_cache(64)(lens.question)
    items = []
    ignored = []
    table = Palette()
    root = course.resolve(strict=True).parent
    records = sha256()
    kinds = {}
    spans = 0
    with course.open(encoding="utf-8") as f:
        for j, line in enumerate(f, 1):
            try:
                r = json.loads(line)
                if set(r) != {"page", "question", "answers"}:
                    raise ValueError("Use page, question and answers")
                page = item(root, r["page"])
                q = item(root, r["question"])
                records.update(
                    (
                        signature(page)
                        + signature(q)
                        + signature(json.dumps(r["answers"], ensure_ascii=False))
                    ).encode()
                )
                view = opened(page).observe(ask(q)[0])
                hits = labels(view, r["answers"])
                if not hits:
                    if skip_missing:
                        ignored.append(j)
                        continue
                    raise ValueError("No answer found on the proposed page")
                items.append(Example.encode(lens, view, hits, table))
                kinds[type(page).__name__] = kinds.get(type(page).__name__, 0) + 1
                spans += len(hits)
            except (IndexError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"Check lesson {j}. {exc}") from exc
            if j % 1000 == 0:
                print("prepared", j, flush=True)
    first = items[0] if items else None
    if first is None:
        raise ValueError("No usable lessons")
    return dict(
        format=VERSION,
        parent=SOURCE_SHA,
        records=records.hexdigest(),
        file=digest(course),
        active=len(items),
        ignored=ignored,
        shapes=len(table.slots),
        windows=sum(v.shape[0] for v in items),
        kinds=kinds,
        spans=spans,
        max_marks=max(len(v.own) for v in items),
        max_stop=max(int((v.spans[:, 1] - v.spans[:, 0]).max()) for v in items),
        assets=save(out, items, table),
    )
