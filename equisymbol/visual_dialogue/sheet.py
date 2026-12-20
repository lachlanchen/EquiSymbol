"""A bounded visible proxy for a high resolution inline sheet.

The proxy is the image tensor actually presented to the vision backbone.
Each merged patch recovers a 32 x 32 block of three-channel samples.
No OCR, region selector or new vision weights are involved.
"""

from __future__ import annotations
from io import BytesIO

from PIL import Image, ImageOps
import torch
from radial.stream_folio import Glyph
from . import ink, mixed, prompt

MAX_SHEET = 48_000_000
MAX_BYTES = 32 << 20
RAW_INLINE = 11_000_000


def picture(plane):
    """Unpack a static image's temporal duplicate and spatial merge order."""
    t, h, w = plane.grid
    if (
        t != 1
        or h % 2
        or w % 2
        or min(h, w) < 2
        or tuple(plane.values.shape) != (h * w, 1536)
    ):
        raise ValueError("Expected a static merged patch grid")
    v = plane.values
    raw = v.add(1).mul_(127.5).round_().byte()
    if not torch.equal(raw.float().sub_(127.5).div_(127.5), v):
        raise ValueError("The proposed display would change the image samples")
    tiled = raw.reshape(h // 2, w // 2, 2, 2, 3, 2, 16, 16)
    if not torch.equal(tiled[..., 0, :, :], tiled[..., 1, :, :]):
        raise ValueError("Two different frames cannot be shown as one")
    pixels = tiled[..., 0, :, :].permute(0, 2, 5, 1, 3, 6, 4).reshape(h * 16, w * 16, 3)
    return Image.fromarray(pixels.cpu().numpy())


def compact(proc, image, limit):
    """Check exact equivalence at the model boundary before discarding any resolution."""
    original = prompt.Plane.prepare(proc, image, limit)
    display = picture(original)
    replay = prompt.Plane.prepare(proc, display, limit)
    if replay.grid != original.grid or not torch.equal(replay.values, original.values):
        raise ArithmeticError("The smaller sheet changed the model input")
    return display


def inline(proc, data, n=2, *, details=None):
    """Return an editable unlabelled image at its own or the model's resolution."""
    if (
        not isinstance(data, bytes)
        or not 0 < len(data) <= MAX_BYTES
        or not 1 <= n <= mixed.LARGEST
    ):
        raise ValueError("Expected a bounded image and a valid picture count")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as src:
            w, h = src.size
            if (
                getattr(src, "n_frames", 1) != 1
                or w * h > MAX_SHEET
                or max(w, h) > 16384
                or min(w, h) < 1
            ):
                raise ValueError(
                    "Use a static image up to 48 megapixels and 16,384 pixels on each side"
                )
            if details is not None:
                details.update(source=w * h, displayed=w * h, compacted=False)
            if w * h <= min(RAW_INLINE, 22_000_000 // n):
                return Glyph.from_image(ink.photo(data))
            rgb = ImageOps.exif_transpose(src)
            if rgb.mode != "RGB":
                alpha = rgb.convert("RGBA")
                rgb = Image.new("RGB", alpha.size, "white")
                rgb.paste(alpha, mask=alpha.getchannel("A"))
            shown = compact(proc, rgb, mixed.BUDGET // n)
            if details is not None:
                details.update(compacted=True, displayed=shown.width * shown.height)
            return Glyph.from_image(shown)
    except (Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise ValueError("Expected a readable JPEG, PNG or WebP") from e
