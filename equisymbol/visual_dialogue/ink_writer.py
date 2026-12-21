"""Write physical paths with the untied output head, optionally from a visual adapter."""

from contextlib import nullcontext
import torch

from . import prompt, network as n
from .surface import Surface


@torch.inference_mode()
def write(
    net,
    requests,
    delta=None,
    *,
    limit=32,
    before_feedback=None,
    intervene=None,
    inspect=None,
):
    """Use the frozen optical and language layers with read-back after each choice."""
    if not requests or not 1 <= limit <= 1024 or net.training:
        raise ValueError("Use a nonempty request batch and a bounded number of steps")
    trunk = net.model
    pens = [
        Surface(
            before_feedback=None
            if before_feedback is None
            else lambda t, a, i=i: before_feedback(i, t, a),
            intervene=None
            if intervene is None
            else lambda t, p, m, i=i: intervene(i, t, p, m),
        )
        for i in range(len(requests))
    ]
    args, _, _ = prompt.batch(trunk, requests, device=trunk.device, pad_left=True)
    cache = None
    with delta.apply_to(trunk) if delta is not None else nullcontext():
        for turn in range(limit):
            out = trunk(**args, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            # Preserve the native logits_to_keep=1 rank and strides. The
            # bfloat16 matmul may change if the time axis is dropped first.
            logits = net.lm_head(out.last_hidden_state[:, -1:, :])[:, 0].float()
            if inspect is not None:
                inspect(turn, logits)
            values = [
                p.step(line) if not p.closed else prompt.PAD
                for p, line in zip(pens, logits.cpu().numpy(), strict=True)
            ]
            if all(p.closed for p in pens):
                break
            args = n.next_input(
                args["attention_mask"],
                args["position_ids"],
                torch.tensor(values, device=trunk.device).unsqueeze(-1),
            )
            del out, logits
    return [p.finish() for p in pens]
