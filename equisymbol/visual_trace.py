"""Read a page through the attention of an unmodified Qwen3-VL trunk.

No language head, generated tokens, transcript, target or object label is used
here. Question and page are separate pictures. Typed questions are optional.
Spatial rows retain the detector's original order throughout.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
PITCH = 32
PAGE_PATCHES = 2048
ASK_PATCHES = 256
BATCH = 4
TYPED = "Copy the shortest continuous passage fragment that exactly answers the question. Give only that fragment in the original language. Question — "
PICTURED = "Read the question in the second image. Copy the shortest continuous fragment of the first image that exactly answers it. Give only that fragment in the original language. Question — "
MODES = ("typed", "pictured")
CHANNELS = 3
SCALE = 30.0
PACKING = torch.float8_e4m3fn


@lru_cache(maxsize=4)
def _font(name):
    return ImageFont.truetype(str(name), 28)


def typeset(text, font=FONT):
    """Reference print for controlled comparisons. Photos need no such face."""
    face = _font(font)
    if not text.strip() or len(text) > 4096:
        raise ValueError("Require one readable question")
    rows = []
    for ln in text.splitlines():
        row = ""
        for word in ln.split(" "):
            trial = row + " " + word if row else word
            if face.getlength(trial) <= 972:
                row = trial
            else:
                if row:
                    rows.append(row)
                row = word
                if face.getlength(row) > 972:
                    row = ""
                    for c in word:
                        if face.getlength(row + c) > 972:
                            rows.append(row)
                            row = c
                        else:
                            row += c
        rows.append(row)
    width = max(320, ((int(max(map(face.getlength, rows))) + 81) // 32) * 32)
    height = max(96, ((len(rows) * 40 + 63) // 32) * 32)
    if width * height > PITCH * PITCH * ASK_PATCHES:
        raise ValueError("Supply a shorter question")
    page = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(page)
    for i, row in enumerate(rows):
        draw.text((20, (height - 40 * len(rows)) // 2 + 40 * i), row, fill=0, font=face)
    f = BytesIO()
    page.save(f, "PNG")
    return f.getvalue()


def picture(data):
    with Image.open(BytesIO(data)) as src:
        if src.width * src.height > 32_000_000 or min(src.size) < 16:
            raise ValueError("Expected a single legible page")
        im = ImageOps.exif_transpose(src)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            out = Image.new("RGB", im.size, "white")
            out.paste(rgba, mask=rgba.getchannel("A"))
            return out
        return im.convert("RGB")


@dataclass(frozen=True)
class Part:
    ids: torch.Tensor
    pixels: torch.Tensor | None = None
    grid: torch.Tensor | None = None

    @property
    def length(self):
        return self.ids.numel()


def _join(parts):
    frames = [p for p in parts if p.grid is not None]
    if not frames:
        return None, None
    return torch.cat([p.pixels for p in frames]), torch.cat([p.grid for p in frames])


def _pixels(proc, img, limit):
    z = proc.image_processor(
        images=[img],
        return_tensors="pt",
        size={"shortest_edge": 65536, "longest_edge": PITCH * PITCH * limit},
    )
    t, h, w = z.image_grid_thw[0].tolist()
    if t != 1 or h * w > limit * 4 or h % 2 or w % 2:
        raise ValueError("Unexpected merge grid")
    return z.pixel_values, z.image_grid_thw, (h * w) // 4


def _parts(proc, question, image_tokens):
    content = [dict(type="image")]
    if isinstance(question, str):
        ids = proc.tokenizer.encode(question, add_special_tokens=False)
        if (
            not question.strip()
            or len(ids) > 512
            or set(ids).intersection(proc.tokenizer.all_special_ids)
        ):
            raise ValueError("Expected ordinary text without control tokens")
        content.append(dict(type="text", text=TYPED + question))
    else:
        content.extend([dict(type="text", text=PICTURED), dict(type="image")])
    t = proc.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    ids = proc.tokenizer.encode(t, add_special_tokens=False)
    key = proc.image_token_id
    k = ids.index(key)
    if k == 0 or ids.count(key) != 1 + int(image_tokens != 0):
        raise ValueError("Unexpected image positions")
    prefix, suffix = ids[:k], ids[k + 2 :]
    if image_tokens:
        j = suffix.index(key)
        suffix = suffix[:j] + [key] * image_tokens + suffix[j + 1 :]
    return prefix, [ids[k + 1]], suffix


def prepare_page(proc, im):
    pixels, grid, m = _pixels(proc, im, PAGE_PATCHES)
    a, b, _ = _parts(proc, "?", 0)
    return Part(torch.tensor([a + [proc.image_token_id] * m + b]), pixels, grid)


def prepare_question(proc, q):
    if isinstance(q, str):
        pixels, grid, m = None, None, 0
    else:
        pixels, grid, m = _pixels(proc, picture(q), ASK_PATCHES)
    _, _, suffix = _parts(proc, q, m)
    return Part(torch.tensor([suffix]), pixels, grid)


def _positions(trunk, ids, grids):
    return trunk.get_rope_index(
        ids, image_grid_thw=grids, attention_mask=torch.ones_like(ids)
    )[0]


def spatial_grid(boxes, size, device):
    """Six stratified positions inside each rectangle on the original raster."""
    xy = torch.as_tensor(boxes, dtype=torch.float32, device=device).view(-1, 1, 4)
    steps = xy.new_tensor([[x, y] for y in (0.25, 0.75) for x in (1 / 6, 0.5, 5 / 6)])
    pixels = xy[:, :, :2] + steps * (xy[:, :, 2:] - xy[:, :, :2])
    return pixels.mul(2) / xy.new_tensor([size[1], size[0]]) - 1


def pool(field, grid, shape):
    """[batch, channels, patches] -> [batch, words, channels]."""
    b, c, _ = field.shape
    planes = field.reshape(b, c, *shape)
    samples = F.grid_sample(
        planes.float(),
        grid.expand(b, -1, -1, -1),
        align_corners=False,
        padding_mode="border",
    )
    return samples.mean(-1).transpose(1, 2)


def pack(vector):
    # All rows have comparable RMS. Keep the signed exponent on outliers.
    x = vector.float()
    z = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-12)
    return z.contiguous().to(PACKING).view(torch.uint8)


def unpack(packed):
    return packed.contiguous().view(PACKING).float()


@dataclass
class Frame:
    page: Part
    boxes: torch.Tensor
    layout: tuple[int, int]
    start: int
    cache: object
    words: torch.Tensor


@dataclass
class Answers:
    """Pre-answer fields only. All arrays are unsigned bytes."""

    attention: torch.Tensor
    summary: torch.Tensor


class Capture:
    """Only the suffix queries are needed. Never materialize square attention."""

    def __init__(self, lm):
        self.q = [None] * len(lm.layers)
        self.rot = None
        self.handles = []
        self.lm = lm

    def __enter__(self):
        def rotation(m, a, x):
            self.rot = x

        self.handles.append(self.lm.rotary_emb.register_forward_hook(rotation))
        for i, layer in enumerate(self.lm.layers):

            def take(m, a, x, n=i):
                self.q[n] = x

            self.handles.append(layer.self_attn.q_norm.register_forward_hook(take))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def rotated(self, begin=0):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        c, s = (v[:, begin:] for v in self.rot)
        b, t, h, d = self.q[0].shape
        q = (
            torch.stack(self.q, dim=2)[:, begin:]
            .reshape(b, t - begin, -1, d)
            .transpose(1, 2)
        )
        q, _ = apply_rotary_pos_emb(q, q, c, s)
        return q.reshape(b, len(self.q), h, t - begin, d)


def attention_field(q, cache, start, patches, lengths, grid, layout):
    """Head-wise evidence, conditional on attending to the page.

    Three maps: final position, its previous five positions, and each
    head's strongest look from the rest of the question. Pool the maps
    over physical rectangles before logarithmic companding.
    """
    b, depth, h, t, d = q.shape
    rows = torch.arange(t, device=q.device).view(1, 1, 1, t, 1)
    delta = lengths.view(-1, 1, 1, 1, 1) - rows
    block = max(1, min(depth, 20_000_000 // (b * h * t * patches)))
    results = []
    for i in range(0, depth, block):
        stop = min(i + block, depth)
        k = torch.cat(
            [
                cache.layers[j].keys[:, :, start : start + patches]
                for j in range(i, stop)
            ],
            dim=0,
        )
        _, g, p, _ = k.shape
        if p != patches or h % g:
            raise ValueError("Inconsistent attention geometry")
        cols = q[:, i:stop].reshape(b, stop - i, g, -1, d)
        scores = (cols @ k.transpose(-1, -2)).view(b, stop - i, h, t, p)
        a = torch.softmax(scores.float() * (d**-0.5), dim=-1)
        last = (a * (delta == 1)).sum(3)
        near = (a * ((delta > 1) & (delta <= 6))).sum(3) / 5
        focus = (a * (delta > 6)).amax(3)
        fields = torch.stack((last, near, focus), dim=3).flatten(1, 3)
        local = pool(fields, grid, layout)
        results.append(
            (SCALE * torch.log1p(local * patches))
            .round()
            .clamp_(0, 255)
            .to(torch.uint8)
        )
    return torch.cat(results, dim=-1)


def per_question(frame, q, last, lengths):
    h, w = frame.layout
    x = attention_field(
        q, frame.cache, frame.start, h * w, lengths, frame.boxes, frame.layout
    )
    final = last[torch.arange(q.shape[0], device=q.device), lengths - 1]
    return Answers(x, pack(final))


def _visual_args(values, grid, device):
    if grid is None:
        return {}
    return dict(pixel_values=values.to(device), image_grid_thw=grid.to(device))


def _expand(cache, n):
    """An ephemeral batch of independent continuations. No answer enters the page."""
    from transformers.cache_utils import DynamicCache

    layers = tuple(
        tuple(getattr(a, f).expand(n, -1, -1, -1) for f in ("keys", "values"))
        for a in cache.layers
    )
    return DynamicCache.from_legacy_cache(layers)


class Vision:
    """Single-owner page/session reader. No state shared between different requests."""

    def __init__(self, trunk):
        if trunk.training or any(p.requires_grad for p in trunk.parameters()):
            raise ValueError("Use a frozen visual backbone in eval mode")
        self.trunk = trunk
        self.device = next(trunk.parameters()).device
        self.index = trunk.config.image_token_id

    @torch.inference_mode()
    def encode(self, page, boxes, size):
        m = torch.where(page.ids[0] == self.index)[0]
        h, w = page.grid[0, 1:].tolist()
        shape = h // 2, w // 2
        if m.numel() != shape[0] * shape[1] or int(m[-1] - m[0] + 1) != m.numel():
            raise ValueError("Misplaced page keys")
        positions = _positions(self.trunk, page.ids, page.grid)
        result = self.trunk(
            input_ids=page.ids.to(self.device),
            position_ids=positions.to(self.device),
            **_visual_args(page.pixels, page.grid, self.device),
            use_cache=True,
        )
        start = int(m[0])
        index = spatial_grid(boxes, size, self.device)
        column = result.last_hidden_state[:, start : start + len(m)].transpose(1, 2)
        embedded = pool(column, index, shape)
        return Frame(
            page, index, shape, start, result.past_key_values, pack(embedded[0])
        )

    @torch.inference_mode()
    def query(self, frame, questions):
        if not 1 <= len(questions) <= BATCH:
            raise ValueError("Incorrect number of continuations")
        page = frame.page
        n = len(questions)
        t = max(p.length for p in questions)
        masks = []
        ids = []
        for a in questions:
            # Positions refer to all media in the full prompt, including the page.
            grids = page.grid if a.grid is None else torch.cat([page.grid, a.grid])
            pos = _positions(self.trunk, torch.cat([page.ids, a.ids], 1), grids)
            masks.append(F.pad(pos[:, :, page.length :], (0, t - a.length)))
            ids.append(F.pad(a.ids, (0, t - a.length)))
        positions = torch.cat(masks, 1).to(self.device)
        questions_ids = torch.cat(ids).to(self.device)
        px, grids = _join(questions)
        lengths = torch.tensor([p.length for p in questions], device=self.device)
        if min(p.length for p in questions) < 7:
            raise ValueError("Missing prompt")
        with Capture(self.trunk.language_model) as capture:
            # Right padding is strictly in the future of every retained row.
            result = self.trunk(
                input_ids=questions_ids,
                position_ids=positions,
                past_key_values=_expand(frame.cache, n),
                **_visual_args(px, grids, self.device),
                use_cache=True,
            )
        return per_question(frame, capture.rotated(), result.last_hidden_state, lengths)

    @torch.inference_mode()
    def combined(self, frame, question):
        """Independent full prompt for verification of the split calculation."""
        page = frame.page
        px, grid = _join([page, question])
        ids = torch.cat((page.ids, question.ids), dim=1)
        positions = _positions(self.trunk, ids, grid)
        with Capture(self.trunk.language_model) as capture:
            res = self.trunk(
                input_ids=ids.to(self.device),
                position_ids=positions.to(self.device),
                **_visual_args(px, grid, self.device),
                use_cache=True,
            )
        full = Frame(
            page,
            frame.boxes,
            frame.layout,
            frame.start,
            res.past_key_values,
            frame.words,
        )
        return per_question(
            full,
            capture.rotated(page.length),
            res.last_hidden_state[:, page.length :],
            torch.tensor([question.length], device=self.device),
        )
