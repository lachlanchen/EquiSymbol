"""One visual context, two routes back to the glyph stream.

Quoting copies the original pixels. Completion predicts missing pictures
and sends *only* the displayed image to the optional spelling readout.
This module does not import or load either training teacher.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from safetensors.torch import load
import numpy as np
import torch

from radial.stream_folio import Folio, Glyph
from radial.stream_image_pointer import CELLS, joint
from radial.stream_reading_pixels import glyph_views, coarse
from radial.stream_scalar import Reading, modes
from radial.stream_typebank import embed
from radial.stream_unlabelled_reader import Reader as OpticalReader, camera
from radial.stream_visual_encoder import Configuration, Context, Names, Paint, GLYPH, MASK, PAD, pick
from radial.stream_visual_quotation import Quoter, INTERACTION

ARMS = ("direct", "shared", "shifted", "text")
TEACHER_LAYERS = (0, 3, 7, 11)
STEPS = (0, 1, 2, 1, 2, 3)
STRIDE = 4
PARAMETERS = 16_377_335
EYE = 908352


class Recurrent(Context):
    """Register each of the four visual blocks once. Apply the middle two twice."""

    def __init__(self):
        super().__init__(Configuration(depth=4))

    def forward(self, glyphs, roles, *, features=None, attend=None):
        x = self.images(glyphs, roles)
        if features is not None:
            if features.shape != x.shape:
                raise ValueError("Invalid layout embedding")
            x = x + features.to(x.dtype)
        b, t, _ = x.shape
        if not t or t % STRIDE or t > self.cfg.groups * STRIDE:
            raise ValueError("Use full four-cell groups within capacity")
        h = x.reshape(b, t // STRIDE, -1)
        valid = None
        if attend is not None:
            if attend.shape != roles.shape or attend.dtype != torch.bool:
                raise ValueError("Require an attendance mask over individual glyphs")
            valid = attend.reshape(b, -1, STRIDE).any(-1)[:, None, None, :]
        angles = self.angle[:, :, : h.size(1)]
        for j in STEPS:
            h = self.layers[j](h, angles, valid)
        y = self.separate(self.finish(h)).reshape(b, t, -1)
        return self.out(y + self.skip(x))


class ContextReader(Quoter):
    """One trunk for selection and restoration. No spelling enters the trunk."""

    def __init__(self):
        super().__init__("pages", Recurrent())
        self.canvas = Paint(self.encoder.cfg)
        self.names = Names().requires_grad_(False)
        if self.size() != PARAMETERS:
            raise ArithmeticError("Changed architecture")

    def size(self):
        return EYE + sum(p.numel() for p in self.parameters())

    def inventory(self):
        parts = dict(
            trunk=sum(p.numel() for p in self.encoder.parameters()),
            camera=EYE,
            drawing=sum(p.numel() for p in self.canvas.parameters()),
            spelling=sum(p.numel() for p in self.names.parameters()),
        )
        parts["selection"] = self.size() - sum(parts.values())
        return parts

    def measurement(self, inputs, roles, sites):
        return pick(self.encoder(inputs, roles), sites)

    def name(self, pixels):
        return self.names(pixels)

    def restore(self, inputs, roles, sites):
        picture = self.canvas(self.measurement(inputs, roles, sites))
        return picture, self.name(picture)

    def answer(self, h, sizes):
        first, last, left, right = self.ends(h).split((1, 1, INTERACTION, INTERACTION), -1)
        return joint(first[..., 0], last[..., 0], left, right, self.length, sizes[:, 0], sizes.sum(-1))

    def forward(self, page, bank):
        return self.answer(self.states(page, bank), page.sizes)


def optical(eye, observations):
    """The same two observations used on the reading path, with no labels."""
    if not observations:
        return torch.empty((0, 384), dtype=torch.float32)
    parts = []
    for i in range(0, len(observations), 1024):
        pixels = np.stack([glyph_views(g) for g in observations[i : i + 1024]])
        high = embed(eye, pixels[:, 1].copy())
        low = torch.from_numpy(coarse(pixels[:, 0])).view(-1, 256).float() / 255
        parts.append(torch.cat([high, low], -1).half().float())
    return torch.cat(parts)


class Reader(OpticalReader):
    def __init__(self, net, eye, tag, checksum):
        if tag not in (*ARMS, "pretrain") or not isinstance(net, ContextReader):
            raise ValueError("Require the visual context reader")
        if any(p.requires_grad for m in (eye, net) for p in m.parameters()):
            raise ValueError("Restore frozen models only")
        if sum(p.numel() for p in eye.parameters()) != EYE:
            raise ValueError("Unexpected camera dimensions")
        super().__init__(net, eye)
        self.device = next(net.parameters()).device
        self.arm = tag
        self.fit = checksum

    @classmethod
    def load(cls, checkpoint, *, arm, checksum, device="cpu"):
        data = Path(checkpoint).read_bytes()
        if not checksum or sha256(data).hexdigest() != checksum:
            raise ValueError("Unauthenticated context reader")
        state = load(data)
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            model = ContextReader()
            frozen = camera(device=device)
        expected = model.state_dict()
        if state.keys() != expected.keys():
            raise ValueError("Incomplete weights")
        for k, t in state.items():
            if (
                t.shape != expected[k].shape
                or t.dtype != expected[k].dtype
                or not torch.isfinite(t).all()
            ):
                raise ValueError("Invalid weights for " + k)
        model.load_state_dict(state, strict=True)
        return cls(model.eval().requires_grad_(False).to(device), frozen, arm, checksum)

    @torch.inference_mode()
    def _predict(self, folio, hidden):
        """Hide arbitrary positions before measurement. Keep the caller's requested order."""
        if not isinstance(folio, Folio) or not 1 <= len(folio) <= CELLS:
            raise ValueError("Supply a glyph stream within capacity")
        indices = tuple(hidden)
        if (
            not indices
            or any(
                not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(folio) for i in indices
            )
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Use distinct zero-based positions")
        n = ((len(folio) + STRIDE - 1) // STRIDE) * STRIDE
        roles = torch.full((1, n), PAD, dtype=torch.long)
        roles[:, : len(folio)] = GLYPH
        roles[:, list(indices)] = MASK
        visible = torch.where(roles[0] == GLYPH)[0].tolist()
        data = torch.zeros((1, n, 384))
        if visible:
            data[0, visible] = optical(self.eye, [folio.cells[i] for i in visible])
        sites = torch.tensor([indices], device=self.device)
        latent = self.layer.measurement(data.to(self.device), roles.to(self.device), sites)
        ink = self.layer.canvas(latent)
        raw = (ink * 255).round().to(torch.uint8)[0]
        rgba = (255 - raw).reshape(-1, 16, 16, 1).expand(-1, -1, -1, 4).clone()
        rgba[..., 3] = 255
        pictures = Folio(tuple(Glyph(16, 16, x.tobytes(), method="context") for x in rgba.cpu().numpy()))
        return pictures.strip_labels(), raw

    @torch.inference_mode()
    def render(self, folio, hidden):
        """Return only committed glyphs. The spelling network does not run."""
        return self._predict(folio, hidden)[0]

    @torch.inference_mode()
    def complete(self, folio, hidden):
        """Obtain an optional name from exactly the bytes in each emitted image."""
        pictures, raw = self._predict(folio, hidden)
        values, logp = modes(self.layer.name(raw.float() / 255))
        return Reading(pictures, tuple(tuple(a) for a in values.tolist()), tuple(logp.tolist()))
