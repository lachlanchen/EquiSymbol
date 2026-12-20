"""Pictured turns for the frozen vision stack. Content in a picture stays in pixels."""

from dataclasses import dataclass

import torch

from . import ink

PAGE = 768
ASK = 384
MAX_PREFIX = 3072
PAD = 151643
END = 151645
IMAGE_ID = 151655
DOUBLE = "The first image is the source. Read the request in the second image and answer it using the first."
SINGLE = "Read the request in this image and answer it."
ROLE = "Read the following source and answer the request.\n\nSource\n"
USER = "\n\nRequest\n"


@dataclass(frozen=True)
class Plane:
    values: torch.Tensor
    grid: tuple[int, int, int]

    @property
    def length(self):
        t, h, w = self.grid
        return (t * h * w) // 4

    @classmethod
    def prepare(cls, proc, image, limit):
        from equisymbol.visual_trace import _pixels

        v, g, n = _pixels(proc, image, limit)
        item = cls(v, tuple(g[0].tolist()))
        if item.length != n or v.shape != (4 * n, 1536):
            raise ValueError("Unexpected spatial layout")
        return item


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]
    planes: tuple[Plane, ...]

    def __post_init__(self):
        if not (0 < len(self.ids) <= MAX_PREFIX) or sum(
            x.length for x in self.planes
        ) != self.ids.count(IMAGE_ID):
            raise ValueError("Unexpected visual sequence length")


def script(tokenizer, turns, lengths):
    """Insert only image placeholders and user-visible text into a user turn."""
    content = []
    for piece in turns:
        if piece is None:
            content.append(dict(type="image"))
        else:
            if not isinstance(piece, str) or not piece.strip():
                raise ValueError("A request must contain visible text")
            if (
                len(piece) > 16384
                or "<|" in piece
                or any(
                    x >= PAD for x in tokenizer.encode(piece, add_special_tokens=False)
                )
            ):
                raise ValueError("Unsupported length or internal role")
            content.append(dict(type="text", text=piece))
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if ids.count(IMAGE_ID) != len(lengths) or len(lengths) > 2:
        raise ValueError("Image placeholders do not agree with the planes")
    active = iter(lengths)
    out = []
    for t in ids:
        if t == IMAGE_ID:
            n = next(active)
            if n <= 0:
                raise ValueError("Empty photograph")
            out.extend([t] * n)
        else:
            out.append(t)
    if not 0 < len(out) <= MAX_PREFIX:
        raise ValueError("Use a shorter question or page")
    return tuple(out)


def roles(question, page, pictured):
    if pictured:
        return [None, None, DOUBLE] if page else [None, SINGLE]
    return [None, question] if page else [question]


# These layout controls have no printable rectangle. This print path supports
# the ordinary left-to-right layout and shaped runs described in ink.py.
NON_PRINTING = "\u200b\ufeff\u200e"


def drawable(value):
    if isinstance(value, ink.Pieces):
        value = value.text
    if isinstance(value, str):
        return value.translate(dict.fromkeys(map(ord, NON_PRINTING)))
    return value


def direct(question, page=None):
    return question if page is None else ROLE + page + USER + question


def request(proc, question, *, page=None, as_picture=True, serif=False, damage=0):
    """Text, token pieces and packets take the same role as an uncut photograph.

    as_picture=False is an explicit typed control, and only affects the
    question. A supplied page is always a picture, even for a typed request.
    """
    planes = []
    if page is not None:
        planes.append(Plane.prepare(proc, ink.snapshot(drawable(page)), PAGE))
    if as_picture:
        planes.append(
            Plane.prepare(
                proc, ink.snapshot(drawable(question), serif=serif, damage=damage), ASK
            )
        )
    elif not isinstance(question, str):
        raise ValueError(
            "Use the picture path for photographs, packets and token streams"
        )
    ids = script(
        proc.tokenizer,
        roles(question, page is not None, as_picture),
        [s.length for s in planes],
    )
    return Prompt(ids, tuple(planes))


def positions(trunk, ids, mask, grids):
    """Use the pretrained three-axis positions, and a separate monotone causal clock."""
    values, deltas = trunk.get_rope_index(
        ids, image_grid_thw=grids, attention_mask=mask
    )
    clock = torch.arange(ids.shape[1]).reshape(1, 1, -1).expand(1, ids.shape[0], -1)
    return torch.cat((clock, values), 0), deltas


def batch(trunk, prompts, *, device, completion=None, pad_left=False, pad_to=1):
    if not prompts or (pad_left and completion is not None) or pad_to < 1:
        raise ValueError("Unusable batch")
    rows = [p.ids for p in prompts]
    lengths = [len(p) for p in rows]
    if completion is not None:
        rows = [p + tuple(c[:-1]) for p, c in zip(rows, completion, strict=True)]
    width = max(map(len, rows))
    width = ((width + pad_to - 1) // pad_to) * pad_to
    ids = torch.full((len(rows), width), PAD, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, r in enumerate(rows):
        j = width - len(r) if pad_left else 0
        ids[i, j : j + len(r)] = torch.tensor(r)
        mask[i, j : j + len(r)] = 1
    flat = [plane for item in prompts for plane in item.planes]
    grid = torch.tensor([x.grid for x in flat]) if flat else None
    pos, delta = positions(trunk, ids, mask, grid)
    # Right padding succeeds all queried positions and cannot affect a
    # causal prefix. Left padding for generation must be masked explicitly.
    result = dict(input_ids=ids.to(device), position_ids=pos.to(device))
    if pad_left:
        result["attention_mask"] = mask.to(device)
    if flat:
        result.update(
            pixel_values=torch.cat([x.values for x in flat]).to(device),
            image_grid_thw=grid.to(device),
        )
    return result, lengths, delta.to(device)
