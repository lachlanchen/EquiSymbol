"""Keep the trained inclusion and order laws, without the retired coordinate head."""

from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load
from . import visual_order as o, fovea, volume

ROOT = volume.BASE / "models/glyph-stream/visible-subject"


class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        net = o.Direction()
        self.strokes = net.strokes
        self.lines = net.lines
        self.vote = net.vote
        self.intent = net.intent

    def forward(self, pixels, wh):
        coarse = self.lines(self.strokes(pixels))
        x = self.vote(coarse).float().flatten(2)
        valid = o.mask(coarse, wh, 16).flatten(1)[:, None, :]
        mean = (x * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        peak = x.masked_fill(~valid, -1e4).amax(-1)
        return self.intent(torch.cat([mean, peak], 1)).float()

    @torch.inference_mode()
    def read(self, photo):
        if self.training:
            raise ValueError("Freeze the reader first")
        x, wh = fovea.grid([photo])
        probs = self(x.float() / 255, wh).softmax(-1)[0].tolist()
        return dict(
            reverse=probs[2] > probs[1],
            probabilities=probs,
            state=o.DIRECTIONS[probs.index(max(probs))],
        )


def load_model(factory, filename, pin):
    raw = Path(filename).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Mismatched visual parameters")
    model = factory()
    model.load_state_dict(load(raw), strict=True)
    if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError("Nonfinite state")
    return model.eval().requires_grad_(False)
