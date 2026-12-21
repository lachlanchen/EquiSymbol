"""Observe only the final query of an intact document request."""

from dataclasses import dataclass
from contextlib import contextmanager

import torch
from equisymbol.visual_dialogue import prompt, reading_field as field


def projected(query, key, raw_values, cos, sin):
    """Match the decoder's native rotary computation, then use float32."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    if (
        query.size(0) != 1
        or query.shape[2] % key.shape[2] != 0
        or query.shape[:2] != key.shape[:2]
        or raw_values.numel() != key.numel()
    ):
        raise ValueError("Wrong self-attention layout")
    q, k = apply_rotary_pos_emb(query.transpose(1, 2), key.transpose(1, 2), cos, sin)
    v = raw_values.reshape_as(key).transpose(1, 2)
    return q[0, :, -1].float(), k[0].float(), v[0].float()


def laws(q, k, v, scale, left, n, keep=None):
    """One probability and a normalised change measure on every image site."""
    g = k.size(0)
    if not (
        q.size(0) % g == 0 and k.shape == v.shape and 0 < left < left + n < k.size(1)
    ):
        raise ValueError("Incorrect visual interval or key layout")
    score = q.reshape(g, -1, q.shape[-1]) @ k.transpose(1, 2)
    p = (score * scale).softmax(-1)
    y = p @ v
    # A large common offset can make E|v|²−|Ev|² inaccurate. Centre first.
    delta = torch.linalg.vector_norm(v[:, None] - y[:, :, None], dim=-1)
    s = (p * delta.square()).sum(-1).sqrt()
    constant = (v == v[:, :1]).all(-1).all(-1)[:, None]
    inv = torch.where((s > 0) & ~constant, s.reciprocal(), 0.0)
    visual = slice(left, left + n)
    m = p[:, :, visual]
    b = m * delta[:, :, visual] * inv[:, :, None]
    means = torch.stack((b.mean((0, 1)), m.mean((0, 1))), 1)
    if keep is None:
        return means, None
    # Recompute the actual average of the retained support conditional on
    # survival. No subtraction of an almost-unit discarded mass is needed.
    u = p.clone()
    u[:, :, visual] *= keep
    rem = u.sum(-1)
    candidate = (u / rem[:, :, None]) @ v
    diff = torch.linalg.vector_norm(candidate - y, dim=-1) * inv
    d = (diff * rem).mean()
    return means, torch.stack((d, rem.mean(), (diff * rem).mean() / rem.mean()))


def separate(q, k, v, scale, left, n):
    """Independent CPU float64, one query head at a time."""
    import numpy as np

    queries, keys, values = [x.detach().double().cpu().numpy() for x in (q, k, v)]
    avg = np.zeros((n, 2), np.float64)
    for h, question in enumerate(queries):
        j = h * len(keys) // len(queries)
        dots = np.einsum("ij,j->i", keys[j], question) * scale
        a = np.exp(dots - dots.max())
        a /= a.sum()
        y = np.einsum("i,ij->j", a, values[j])
        length = np.sqrt(np.square(values[j] - y).sum(1))
        s = np.sqrt(a @ np.square(length))
        avg[:, 1] += a[left : left + n]
        if s and np.any(values[j] != values[j, 0]):
            avg[:, 0] += (a * length)[left : left + n] / s
    return avg / len(queries)


def complete(v):
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError("Two measures required")
    pair = v.double()
    extra = 1 - pair.sum(0, keepdim=True)
    if not torch.isfinite(pair).all() or pair.min() < 0 or extra.min() < -2.0e-5:
        raise ArithmeticError("Site mass exceeds its theoretical range")
    law = torch.cat((pair, extra.clamp_min(0)))
    return (law / law.sum(0)).float()


@dataclass
class Reading:
    layout: tuple
    activations: torch.Tensor
    measures: torch.Tensor
    check: dict
    selection: dict | None


@contextmanager
def observe(net, target, *, plan=None, independent=False):
    if len(target.planes) != 1 or net.training:
        raise ValueError("Use one page on a frozen model")
    first = target.ids.index(prompt.IMAGE_ID)
    plane = target.planes[0]
    n = plane.length
    shape = field.shape(plane)
    if target.ids[first : first + n] != (prompt.IMAGE_ID,) * n:
        raise ValueError("Missing visual features")
    features = {}
    seconds = []
    means = []
    reference = []
    retained = []
    handles = []

    def extract(layer, args, kwargs):
        value = kwargs["inputs_embeds"]
        if value.size(0) != 1 or value.size(1) != len(target.ids) or "page" in features:
            raise ValueError("Incorrect visual plane at the language layer")
        page = value[0, first : first + n].clone()
        features["page"] = page
        if plan is not None:
            choice = plan(page, shape)
            features["choice"] = choice
            mask = torch.zeros(n, dtype=torch.bool, device=page.device)
            mask[list(choice["response"].keep)] = True
            features["mask"] = mask

    def take(tag):
        def copy(mod, args, out):
            features[tag] = out

        return copy

    def read(mod, args, kwargs, out):
        if mod.layer_idx != len(means):
            raise RuntimeError("Wrong sequence of blocks")
        q, k, v = projected(
            features.pop("q"),
            features.pop("k"),
            features.pop("v"),
            *kwargs["position_embeddings"],
        )
        power, error = laws(q, k, v, mod.scaling, first, n, features.get("mask"))
        means.append(power)
        if error is not None:
            retained.append(error[:2])
        if independent:
            ref = separate(q, k, v, mod.scaling, first, n)
            reference.append(torch.from_numpy(ref))
            seconds.append(
                float((power.detach().cpu().double() - reference[-1]).abs().max())
            )

    text = net.model.language_model
    report = []
    try:
        handles.append(text.register_forward_pre_hook(extract, with_kwargs=True))
        for layer in text.layers:
            att = layer.self_attn
            handles.extend(
                (
                    att.q_norm.register_forward_hook(take("q")),
                    att.k_norm.register_forward_hook(take("k")),
                    att.v_proj.register_forward_hook(take("v")),
                    att.register_forward_hook(read, with_kwargs=True),
                )
            )
        yield report
        if len(means) != len(text.layers) or not means:
            raise RuntimeError("Incomplete language pass")
        avg = torch.stack(means).double().mean(0)
        target_law = complete(avg).cpu()
        check = {}
        if retained:
            if len(retained) != len(means):
                raise ValueError("Lost the reduced view")
            values = torch.stack(retained).double().mean(0)
            d, rem = values.tolist()
            if not torch.isfinite(values).all() or rem <= 0:
                raise ArithmeticError("Insufficient surviving mass")
            check.update(observed=d / rem, retained=rem)
        if independent:
            direct = torch.stack(reference).mean(0)
            delta = complete(direct).double() - target_law.double()
            check.update(
                max_mean_error=delta.abs().amax(0).tolist(),
                max_layer_error=max(seconds),
                mean_tv=(0.5 * delta.abs().sum(0)).tolist(),
            )
            if max(check["max_mean_error"]) >= 0.001:
                raise ArithmeticError("Reference did not reproduce image attention")
        report.append(
            Reading(shape, features["page"], target_law, check, features.get("choice"))
        )
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def teach(net, target, *, plan=None, independent=False):
    with observe(net, target, plan=plan, independent=independent) as report:
        field.prefill(net, target, cache=False)
    return report[0]
