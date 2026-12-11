"""Expanded trainable visual merger and language adapters for the long training run."""
import torch
from torch import nn

from radial.vision_chat import VisionChat


class ResidualProjection(nn.Module):
    def __init__(self, projection, rank=32):
        super().__init__()
        self.original = projection
        self.down = nn.Linear(projection.in_features, rank, bias=False, device=projection.weight.device)
        self.up = nn.Linear(rank, projection.out_features, bias=False, device=projection.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.original(hidden) + self.up(self.down(hidden.float())).to(hidden.dtype)


class LongVisionChat(VisionChat):
    def __init__(self, device, parent, checkpoint=None):
        super().__init__(device, parent)
        for layer in self.model.model.language_model.layers[-16:]:
            layer.self_attn.o_proj = ResidualProjection(layer.self_attn.o_proj)
            layer.mlp.down_proj = ResidualProjection(layer.mlp.down_proj)
        vision = self.model.model.visual
        for merger in [vision.merger, *vision.deepstack_merger_list]:
            merger.linear_fc2 = ResidualProjection(merger.linear_fc2)
        if checkpoint:
            self.restore(checkpoint)
