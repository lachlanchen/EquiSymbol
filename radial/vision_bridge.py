"""Learn four image-merger residuals and a separate, read-only token painter."""
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from radial.long_vision import ResidualProjection
from radial.vision_chat import BLOCKS, VisionChat


class DetachedInkHead(nn.Module):
    def __init__(self, lexical, motor):
        super().__init__()
        self.original = lexical
        self.motor = motor
        self.capture = False
        self.frames = []
        self.last_ink = None

    def forward(self, hidden):
        self.last_ink = None
        if torch.is_grad_enabled() or self.capture:
            self.last_ink = self.motor(hidden.detach().float()).unflatten(-1, (16, 32))
            if self.capture:
                frame = self.last_ink[0, -1].detach().sigmoid().mul(255).round().byte().cpu().numpy()
                self.frames.append(frame)
        return self.original(hidden)


class VisionBridgeChat(VisionChat):
    def __init__(self, device, checkpoint=None, initial_motor=None):
        super().__init__(device)
        language = self.model.model.language_model
        for layer in language.layers[-BLOCKS:]:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, getattr(layer.self_attn, name).original)
        language.embed_tokens = self.model.get_input_embeddings().original
        head = self.model.lm_head
        self.model.lm_head = DetachedInkHead(head.original, head.motor)
        vision = self.model.model.visual
        for merger in [vision.merger, *vision.deepstack_merger_list]:
            merger.linear_fc2 = ResidualProjection(merger.linear_fc2)
        if checkpoint is not None:
            self.restore(Path(checkpoint))
        elif initial_motor is not None:
            with safe_open(str(initial_motor), framework="pt") as source:
                motor = self.model.lm_head.motor
                motor.load_state_dict({name: source.get_tensor("lm_head.motor." + name) for name in motor.state_dict()})
        self.model.eval()
