"""Ask about a page, find one patch from the change in attention, and read its ink.

The two sample rows are positions in a single causal forward pass. No generated
text, proposals from an OCR engine, or category labels enter the locator.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import log

from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

from . import network, prompt, session, surface

OVERVIEW, WHOLE, ZOOM, CAP = 384, 896, 512, 64
WEIGHTS = ("after", "difference", "field")
ORDER = {
    "2b": ("overview", "whole", "field"),
    "8b": ("overview", "whole", "centre", *WEIGHTS),
}
HEADS = {"2b": (28, 16), "8b": (36, 32)}
ROLE = "Answer the question about the document. Give just the short answer, with no explanation.\nQuestion: "
PITCH = 32


@lru_cache(maxsize=1024)
def grid(size, budget):
    """Respect the budget even for tall infographics and very narrow crops."""
    x, y = size
    if min(x, y, budget) < 1:
        raise ValueError("Require a nonempty photograph and at least one site")

    def cost(h, w):
        return (
            abs(log((w * y) / (h * x))) + 0.45 * log(budget / (w * h)),
            -w * h,
            h,
            w,
        )

    return min(
        cost(h, w)
        for h in range(1, budget + 1)
        for w in range(1, budget // h + 1)
        if 5 * h * w >= 4 * budget
    )[2:]


def plane(processor, image, budget):
    h, w = grid(image.size, budget)
    page = image.convert("RGB").resize((w * PITCH, h * PITCH), Image.Resampling.BICUBIC)
    z = processor.image_processor(images=[page], return_tensors="pt", do_resize=False)
    v = z.pixel_values
    if z.image_grid_thw.tolist() != [[1, 2 * h, 2 * w]] or v.shape != (h * w * 4, 1536):
        raise ValueError("Unexpected visual sampling")
    return prompt.Plane(v, (1, h * 2, w * 2))


def shape(plane):
    t, h, w = plane.grid
    if t != 1 or h % 2 or w % 2:
        raise ValueError("Expected a single merged frame")
    return (h // 2, w // 2)


def ask(processor, question, *pictures):
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(pictures) not in (1, 2)
    ):
        raise ValueError("Supply a question and one or two views")
    ids = prompt.script(
        processor.tokenizer,
        [None] * len(pictures) + [ROLE + question],
        [v.length for v in pictures],
    )
    return prompt.Prompt(ids, tuple(pictures))


def sample_logits(query, key, cos, sin, first, length, scale):
    """Two rows x sites x query heads, including the pretrained rotary phase."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    end = first + length
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    if query.shape[0] != 1 or q.shape[1] % k.shape[1] != 0 or end >= q.shape[2] - 1:
        raise ValueError("Require one prompt with a question after the photograph")
    # Reapply the pretrained rotation before slicing the selected sites. K is grouped
    # as in eager attention. This dot product is accumulated in float32.
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q = torch.cat((q[:, :, end : end + 1, :], q[:, :, -1:, :]), 2).float()
    k = k[:, :, first:end, :].float()
    q = q.reshape(1, k.shape[1], -1, 2, k.shape[-1])
    z = (q @ k.unsqueeze(2).transpose(-2, -1)) * scale
    return z.flatten(0, 2).permute(1, 2, 0)


@contextmanager
def observe(model, target):
    """Transient read-only hooks. Remove them before the next token or image."""
    if len(target.planes) != 1:
        raise ValueError("Use one page for the attention observations")
    first = target.ids.index(prompt.IMAGE_ID)
    n = target.planes[0].length
    if (
        target.ids[first : first + n] != (prompt.IMAGE_ID,) * n
        or target.ids[first + n] != model.config.vision_end_token_id
    ):
        raise ValueError("Unexpected page boundaries")
    layers = model.model.language_model.layers
    tape = []
    handles = []
    current = {}

    def save(tag):
        def take(mod, args, out):
            current[tag] = out

        return take

    def read(module, args, kwargs, out):
        if module.layer_idx != len(tape):
            raise RuntimeError("Blocks executed out of order")
        cos, sin = kwargs["position_embeddings"]
        tape.append(
            sample_logits(
                current.pop("q"), current.pop("k"), cos, sin, first, n, module.scaling
            )
        )

    try:
        for block in layers:
            a = block.self_attn
            handles.extend(
                (
                    a.q_norm.register_forward_hook(save("q")),
                    a.k_norm.register_forward_hook(save("k")),
                    a.register_forward_hook(read, with_kwargs=True),
                )
            )
        yield tape
        if len(tape) != len(layers) or current:
            raise RuntimeError("Incomplete observations")
    finally:
        for handle in handles:
            handle.remove()


def project(tape):
    # The same compact observation format is used for fitting and inference.
    observed = torch.cat(tape, dim=-1)
    result = observed.to(dtype=torch.float16)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Non-finite observation")
    return result, observed


def variables(mode):
    if mode not in WEIGHTS:
        raise ValueError("Unknown spatial reader")
    return 1 if mode == "difference" else 2


def direct(observations, coefficient, mode):
    first, second = observations.float().unbind(-3)
    view = second if mode == "after" else second - first
    if coefficient.shape != (variables(mode), view.size(-1)):
        raise ValueError("Wrong head or feature dimensions")
    return view @ coefficient.T


def surround(signal, valid=None):
    """Batch x H x W x terms. Ignore padded squares and off-page neighbours."""
    centre = signal[..., 0]
    if signal.size(-1) == 2:
        local = signal[..., 1]
        if valid is None:
            mean = F.avg_pool2d(
                local.unsqueeze(1), 3, 1, 1, count_include_pad=False
            ).squeeze(1)
        else:

            def mean3(x):
                return F.avg_pool2d(x.unsqueeze(1), 3, 1, 1).squeeze(1)

            mean = mean3(local * valid) / mean3(valid.to(local.dtype)).clamp_min(1 / 10)
        centre = centre + (local - mean)
    return centre if valid is None else centre.masked_fill(~valid, -torch.inf)


def field(observations, hw, coefficient, mode="field"):
    h, w = hw
    scores = direct(observations, coefficient, mode)
    logits = surround(scores.reshape(1, h, w, -1)).view(-1)
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Non-finite evidence")
    return logits.double().softmax(0).reshape(h, w).cpu().numpy()


def window(distribution, size, *, centre=False):
    """Maximise probability in a fixed rectangle. Break ties top to bottom, then left to right."""
    x, y = size
    p = np.asarray(distribution, dtype=np.float64)
    if (
        p.ndim != 2
        or not np.isfinite(p).all()
        or (p < 0).any()
        or abs(p.sum() - 1) > 1.0e-6
    ):
        raise ValueError("Expected a probability map")
    h, w = p.shape
    rows, cols = (h + 3) // 4, (w + 3) // 4
    v = np.lib.stride_tricks.sliding_window_view(p, (rows, cols))
    masses = v.sum(axis=(-1, -2))
    if centre:
        i, j = (h - rows) // 2, (w - cols) // 2
    else:
        i, j = map(int, np.unravel_index(masses.argmax(), masses.shape))
    box = (
        j * x // w,
        i * y // h,
        ((j + cols) * x + w - 1) // w,
        ((i + rows) * y + h - 1) // h,
    )
    return box, float(masses[i, j])


@dataclass
class Prefix:
    last: torch.Tensor
    cache: object
    mask: torch.Tensor
    pos: torch.Tensor
    rows: torch.Tensor | None
    observed: torch.Tensor | None


@torch.inference_mode()
def prefill(model, target, *, watch=False, cache=True):
    step = session.input_step(model.model, target)
    rows = observed = None
    if watch:
        with observe(model, target) as tape:
            out = model.model(**step, use_cache=cache)
        rows, observed = project(tape)
    else:
        out = model.model(**step, use_cache=cache)
    return Prefix(
        out.last_hidden_state[:, -1].clone(),
        out.past_key_values,
        step["attention_mask"],
        step["position_ids"],
        rows,
        observed,
    )


@torch.inference_mode()
def answer(model, prefix, *, before_feedback=None):
    """One real visual pathway, also for a backbone with an untied output projection."""
    pen = surface.Surface(before_feedback=before_feedback)
    last, cache, mask, pos = prefix.last, prefix.cache, prefix.mask, prefix.pos
    if cache is None or cache.get_seq_length() != mask.shape[1]:
        raise ValueError("Cached prompt is missing or consumed")
    for t in range(CAP):
        logits = model.lm_head(last)[0].float().cpu().numpy()
        value = pen.step(logits)
        if pen.closed or t + 1 == CAP:
            break
        step = network.next_input(
            mask, pos, torch.tensor([[value]], device=last.device)
        )
        out = model.model(**step, past_key_values=cache, use_cache=True)
        last, cache, mask, pos = (
            out.last_hidden_state[:, -1],
            out.past_key_values,
            step["attention_mask"],
            step["position_ids"],
        )
    return pen.finish()


def locate(observations, hw, size, coefficient=None, mode="field"):
    """Return the original source address. Never require a spelling of its contents."""
    if mode == "centre":
        h, w = hw
        probability = np.full((h, w), 1 / (h * w), dtype=np.float64)
    elif mode in WEIGHTS and coefficient is not None:
        probability = field(observations, hw, coefficient, mode)
    else:
        raise ValueError("Expected a spatial reader")
    box, mass = window(probability, size, centre=mode == "centre")
    return box, mass, probability


def preserve(crop):
    from equisymbol.visible_reply import Carrier
    from radial.ilm.tokens import lexicon
    from radial.stream_folio import Folio, Glyph

    return Carrier.make(lexicon(), Folio((Glyph.from_image(crop),)))


def parameters(path, scale, device):
    from safetensors.torch import load_file
    from math import prod

    result = load_file(str(path), device=str(device))
    if set(result) != set(ORDER[scale]).intersection(WEIGHTS):
        raise ValueError("Incorrect reader set")
    for arm, x in result.items():
        if (
            x.shape != (variables(arm), prod(HEADS[scale]))
            or x.dtype != torch.float32
            or not x.isfinite().all()
        ):
            raise ValueError("Invalid coefficients")
    return result
