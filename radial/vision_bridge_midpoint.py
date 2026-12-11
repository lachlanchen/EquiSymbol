"""Use the geometric midpoint of each trained and original visual merger weight."""
import torch

from radial.long_vision import ResidualProjection
from radial.vision_bridge import VisionBridgeChat


class MidpointBridgeChat(VisionBridgeChat):
    def __init__(self, device, checkpoint):
        super().__init__(device, checkpoint=checkpoint)
        mergers = [m for m in self.model.model.visual.modules() if isinstance(m, ResidualProjection)]
        if len(mergers) != 4:
            raise ValueError("Expected four visual merger corrections")
        with torch.no_grad():
            for layer in mergers:
                layer.up.weight.mul_(0.5)
