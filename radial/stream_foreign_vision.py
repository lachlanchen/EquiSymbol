"""Vectorize independent picture words in the frozen Qwen vision encoder."""

from __future__ import annotations
import torch
from torch.nn import functional as F
from radial.stream_atlas import SIZE, features


def frames(ink):
    """Use a fixed 32px view for each normalized 48px glyph. High means paper."""
    if ink.dtype != torch.uint8 or ink.ndim != 3 or ink.shape[1:] != (SIZE, SIZE):
        raise ValueError("expected native normalized ink")
    small = F.interpolate(
        ink.float()[:, None], size=(32, 32), mode="bilinear", align_corners=False, antialias=True
    )
    return 255 - small[:, 0].round().clamp(0, 255).to(torch.uint8)


def video_patch(img):
    """Serialize the 2x2 patch grid with an identical second temporal sample."""
    if img.dtype != torch.uint8 or img.ndim != 3 or img.shape[1:] != (32, 32):
        raise ValueError("one complete cell per glyph")
    z = (img.float() * (1 / 255.0) - 0.5) * 2.0
    pixels = z.reshape(-1, 2, 16, 2, 16).transpose(2, 3).reshape(-1, 1, 16, 16)
    return pixels.expand(-1, 6, 16, 16).reshape(-1, 1536).contiguous()


class Individual:
    """One four-patch attention problem per batch element at every layer.

    Passing a *grid* of many symbols as one page would leak surrounding
    context into a dictionary value, including the identity of its neighbours.
    """

    @torch.inference_mode()
    def __init__(self, visual):
        if visual.training:
            raise ValueError("freeze the vision encoder first")
        self.model = visual
        self.like = next(visual.parameters())
        layout = torch.tensor([[1, 2, 2]], device=self.like.device)
        self.position = visual.fast_pos_embed_interpolate(layout).reshape(1, 4, -1)
        phase = visual.rot_pos_emb(layout).reshape(1, 4, 1, -1)
        # Qwen3-VL evaluates the phase functions in the visual encoder's
        # storage dtype. Only the resulting rotation coefficients are
        # promoted for the multiply. Reordering this rounding changes
        # the features of small glyphs in bfloat16.
        phase = torch.cat((phase, phase), -1)
        self.rotation = (phase.cos().float(), phase.sin().float())

    @torch.inference_mode()
    def __call__(self, ink):
        image = frames(ink.to(device=self.like.device))
        z = self.model.patch_embed(video_patch(image).to(self.like)).reshape(len(ink), 4, -1)
        z = z + self.position
        cos, sin = self.rotation

        def rotate(t):
            left, right = t.float().chunk(2, -1)
            return (t.float() * cos + torch.cat((-right, left), -1) * sin).to(t.dtype)

        for block in self.model.blocks:
            a = block.attn
            h = block.norm1(z)
            q, k, v = a.qkv(h).reshape(len(h), 4, 3, a.num_heads, -1).unbind(2)
            p = F.scaled_dot_product_attention(
                rotate(q).transpose(1, 2), rotate(k).transpose(1, 2), v.transpose(1, 2), scale=a.scaling
            )
            z = z + a.proj(p.transpose(1, 2).reshape_as(h))
            z = z + block.mlp(block.norm2(z))
        out = self.model.merger(z.flatten(0, 1))
        if out.shape != (len(ink), self.model.config.out_hidden_size):
            raise ValueError("missing image vector")
        return out.float()


@torch.inference_mode()
def observe(vision, reader, ink, chunk=196):
    """Return visual and handwriting representations. No class metadata."""
    if not len(ink):
        raise ValueError("no glyph")
    prefix = Individual(vision)
    a = []
    for x in ink.split(chunk):
        v = prefix(x)
        h = features(reader.model, x, reader.views, chunk)
        block = torch.cat([F.normalize(v, dim=-1), h.to(v)], dim=-1)
        if not torch.isfinite(block).all():
            raise ValueError("invalid picture representation")
        a.append(block)
    return torch.cat(a)
