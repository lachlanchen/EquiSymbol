"""Reuse the current images before attention, even when the written question changes.

The cache lasts only for one update. An exact tensor and grid comparison
precedes every hit. The text, its position and its causal prefix never reuse
another question's states.
"""

import torch
from equisymbol.visual_dialogue import network as net, prompt
from research.follow_ink.freeze import prepared


class Images:
    def __init__(self, trunk):
        if trunk.training or any(v.requires_grad for v in trunk.parameters()):
            raise ValueError("Require a frozen backbone")
        self.trunk = trunk
        self.last = None
        self.hits = self.misses = 0

    @torch.no_grad()
    def visual(self, pixels, grid):
        if self.last is not None:
            x, g, stack = self.last
            if (
                x.dtype == pixels.dtype
                and x.device == pixels.device
                and g.dtype == grid.dtype
                and g.device == grid.device
                and torch.equal(g, grid)
                and torch.equal(x, pixels)
            ):
                self.hits += 1
                return stack
            del x, g, stack
            self.last = None
        top, lower = self.trunk.get_image_features(pixels, grid)
        stack = (torch.cat(top, dim=0), tuple(lower))
        self.last = (pixels.clone(), grid.clone(), stack)
        self.misses += 1
        return stack

    @torch.no_grad()
    def encode(self, args):
        trunk = self.trunk
        if (
            set(args) != {"input_ids", "position_ids", "pixel_values", "image_grid_thw"}
            or trunk.training
        ):
            raise ValueError(
                "Require one right-padded batch containing static pictures"
            )
        ids = args["input_ids"]
        mask = ids == prompt.IMAGE_ID
        x = trunk.get_input_embeddings()(ids)
        top, lower = self.visual(args["pixel_values"], args["image_grid_thw"])
        if x[mask].shape != top.shape or any(z.shape != top.shape for z in lower):
            raise ArithmeticError("Visual positions and picture samples disagree")
        inputs = x.masked_scatter(mask.unsqueeze(-1), top.to(x.dtype))
        layer = trunk.language_model.layers[net.cut_index(trunk, net.BLOCKS)]

        class Prefix(Exception):
            pass

        def boundary(block, values, kw):
            if kw.get("attention_mask") is not None:
                raise ValueError("Expected causal attention")
            raise Prefix(values[0].detach())

        hook = layer.register_forward_pre_hook(boundary, with_kwargs=True)
        try:
            trunk.language_model(
                inputs_embeds=inputs,
                attention_mask=torch.ones_like(ids),
                position_ids=args["position_ids"],
                visual_pos_masks=mask,
                deepstack_visual_embeds=list(lower),
                use_cache=False,
            )
        except Prefix as result:
            return result.args[0]
        finally:
            hook.remove()
        raise RuntimeError("Missing upper layers")

    @torch.no_grad()
    def batch(self, bank, g):
        args, q, y = prepared(self.trunk, bank, g)
        x = self.encode(args)
        last = x[
            torch.arange(len(q), device=x.device), torch.tensor(q, device=x.device) - 1
        ]
        return x, args["position_ids"], last, q, y
