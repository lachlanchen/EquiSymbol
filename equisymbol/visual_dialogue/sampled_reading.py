"""One visual pass, then give the language model a spatial subset of the page.

The caller supplies an anonymous request. The reply uses the existing
autoregressive pen and reads each emitted glyph sequence back into the model.
"""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace

from PIL import Image
import torch

from . import flow, mixed, network, prompt, session
from . import residual_grid as grid


class Resize:
    """Resize the original picture once, directly to an admissible smaller grid."""

    def __init__(self, proc):
        self.processor = proc.image_processor
        self.original = []

    def __call__(self, *, images, size, return_tensors):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        (im,) = images
        pitch = self.processor.patch_size * self.processor.merge_size
        if pitch != 32:
            raise ValueError("Need a 32-pixel merged step")
        h, w = smart_resize(
            im.height,
            im.width,
            factor=pitch,
            min_pixels=size["shortest_edge"],
            max_pixels=size["longest_edge"],
        )
        h, w = h // pitch, w // pitch
        self.original.append((h, w))
        x, y = grid.smaller(h, w)
        if (h, w) == (x, y):
            out = self.processor(
                images=images, size=size, return_tensors=return_tensors
            )
        else:
            pic = im.resize((pitch * y, pitch * x), Image.Resampling.BICUBIC)
            out = self.processor(
                images=[pic], do_resize=False, size=size, return_tensors=return_tensors
            )
        if out.image_grid_thw.tolist() != [[1, 2 * x, 2 * y]]:
            raise ArithmeticError("Resize disagrees with grid")
        return out


def prepare(proc, q, method):
    if method not in ("full", "small", "linear", "predict", "displaced", "grid"):
        raise ValueError("Unknown visual comparison")
    if method == "small":
        visitor = Resize(proc)
        light = SimpleNamespace(tokenizer=proc.tokenizer, image_processor=visitor)
        plan = mixed.plan(light, q)
        original = (
            tuple(visitor.original[-len(plan.target.planes) :])
            if plan.target.planes
            else ()
        )
    else:
        plan = mixed.plan(proc, q)
        original = tuple(grid.size(v.grid) for v in plan.target.planes)
    return plan, original


def layout(ids, planes, locations, device):
    """Join visual rows back to their own physical positions, preserving all writing."""
    if not planes:
        raise ValueError("Need a picture")
    actual = [i for i, k in enumerate(ids) if k == prompt.IMAGE_ID]
    # No nonzero() call on CUDA and no round trip for the selected indices.
    addresses = []
    frames = []
    visual = last = 0

    def words(to):
        if last < to:
            addresses.append(torch.arange(last, to, device=device))

    for plane, chosen in zip(planes, locations, strict=True):
        n = plane.length
        if visual + n > len(actual) or actual[visual + n - 1] != actual[visual] + n - 1:
            raise ValueError("An image cannot cross a language position")
        start = actual[visual]
        words(start)
        addresses.append(chosen + start)
        frames.append(chosen + visual)
        visual += n
        last = start + n
    if visual != len(actual):
        raise ValueError("Extra image markers")
    words(len(ids))
    return torch.cat(addresses), torch.cat(frames)


def compact(trunk, target, step, method, net):
    # Preserve the three spatial axes. Only the separate sequence clock is
    # dense after removal, so every surviving text position remains causal.
    visual, stack = trunk.get_image_features(
        step["pixel_values"], step["image_grid_thw"]
    )
    chosen = tuple(
        grid.positions(values, p.grid, method, net)
        for values, p in zip(visual, target.planes, strict=True)
    )
    keep, pixels = layout(target.ids, target.planes, chosen, trunk.device)
    ids = step["input_ids"].index_select(1, keep)
    pos = step["position_ids"].index_select(2, keep)
    pos[0, 0] = torch.arange(ids.size(1), device=ids.device)
    words = trunk.get_input_embeddings()(ids)
    mask = ids == prompt.IMAGE_ID
    images = torch.cat(visual).index_select(0, pixels).to(words.dtype)
    joined = words.masked_scatter(mask.unsqueeze(-1), images)
    states = [x.index_select(0, pixels) for x in stack]
    args = dict(
        inputs_embeds=joined,
        position_ids=pos,
        attention_mask=step["attention_mask"].index_select(1, keep),
        visual_pos_masks=mask,
        deepstack_visual_embeds=states,
    )
    return args, chosen


@dataclass
class Sample:
    output: object
    plan: mixed.Plan
    original: tuple
    chosen: tuple | None

    def receipt(self):
        full = tuple(grid.size(p.grid) for p in self.plan.target.planes)
        picks = (
            [x.cpu().tolist() for x in self.chosen]
            if self.chosen is not None
            else [list(range(h * w)) for h, w in full]
        )
        view = self.plan.receipt()
        view.update(original=self.original, encoded=full, locations=picks)
        view["kept"] = sum(map(len, picks))
        view["model_positions"] = (
            view["positions"] - sum(view["pictures"]) + view["kept"]
        )
        return view


@torch.inference_mode()
def read(owner, q, method, net=None, *, limit=48, reconstruct=False, observe=None):
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
        raise ValueError("Invalid generation bound")
    plan, original = prepare(owner.proc, q, method)
    target = plan.target
    with owner.lock, owner.enabled():
        if owner._running:
            raise RuntimeError("A response is already in progress")
        owner._running = True
        try:
            trunk = owner.trunk
            step = session.input_step(trunk, target)
            pen = flow.Pen()
            chosen = None
            if target.planes and (method not in ("full", "small") or reconstruct):
                args, chosen = compact(trunk, target, step, method, net)
                out = trunk.language_model(**args, use_cache=True)
                prefix = args["position_ids"].shape[-1]
            else:
                out = trunk(**step, past_key_values=None, use_cache=True)
                prefix = len(target.ids)
            cache = out.past_key_values
            owner.program.pos.copy_(step["position_ids"][1:, :, -1:])
            choice = flow.reduce(
                network.projector(trunk, out.last_hidden_state[:, -1]).float()
            )
            del out
            for t in range(limit):
                if observe is not None:
                    observe(t, choice.scores)
                code = pen.step(choice)
                if pen.closed or t + 1 == limit:
                    break
                choice = owner.program(cache, code)
            answer = pen.finish()
            if cache.get_seq_length() != prefix + t:
                raise ArithmeticError("Cache length no longer tracks written glyphs")
            return Sample(answer, plan, original, chosen)
        finally:
            owner._running = False
