"""One causal image reader. Low-rank branches can be installed for a single request.

Only visual paths drive generation. The same unmodified vision and language
parameters can also be used for reading source rectangles.
"""

from __future__ import annotations
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
import torch.nn.functional as F

from . import prompt
from .surface import Surface


BLOCKS = 10
RANK = 32
SCALE = 1.0
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.down_proj",
)


class Branch(nn.Module):
    """A zero-initialized update with full precision optimizer parameters."""

    def __init__(self, linear, rank):
        super().__init__()
        self.reduce = nn.Parameter(
            torch.empty(rank, linear.in_features, dtype=torch.float32)
        )
        self.expand = nn.Parameter(
            torch.zeros(linear.out_features, rank, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.reduce, a=5**0.5)

    def forward(self, states):
        x = F.linear(states, self.reduce.to(states.dtype))
        return F.linear(x, self.expand.to(states.dtype)) * SCALE

    def add(self, module, inputs, output):
        return output + self(inputs[0])


class Update(nn.Module):
    def __init__(self, trunk, *, blocks=BLOCKS, rank=RANK):
        super().__init__()
        stack = trunk.language_model.layers
        if not 1 <= blocks <= len(stack) or rank < 1:
            raise ValueError("Invalid factorization")
        self.begin = len(stack) - blocks
        self.rank = rank
        self.in_use = False
        self.deltas = nn.ModuleDict(
            {
                f"{i}_{key.replace('.','_')}": Branch(stack[i].get_submodule(key), rank)
                for i in range(self.begin, len(stack))
                for key in PROJECTIONS
            }
        )

    @contextmanager
    def apply_to(self, trunk):
        # Each service holds the model lock across an entire request.
        if self.in_use:
            raise RuntimeError("The update is already attached")
        handles = []
        self.in_use = True
        try:
            for i, block in enumerate(trunk.language_model.layers):
                if i < self.begin:
                    continue
                for name in PROJECTIONS:
                    delta = self.deltas[f"{i}_{name.replace('.','_')}"]
                    handles.append(
                        block.get_submodule(name).register_forward_hook(delta.add)
                    )
            if len(handles) != len(self.deltas):
                raise RuntimeError("Backbone mismatch")
            yield
        finally:
            for h in handles:
                h.remove()
            self.in_use = False


def cut_index(trunk, blocks):
    lm = trunk.language_model
    pos = len(lm.layers) - blocks
    if pos < len(trunk.config.vision_config.deepstack_visual_indexes) or pos <= 0:
        raise ValueError("The cut must follow the final visual residual")
    return pos


def full(trunk, inputs):
    """Ordinary unbroken causal sequences. Right padding comes after all targets.

    The explicit all-valid vector tells Transformers that different rotary
    coordinates within a picture are not packed training samples.
    """
    if "attention_mask" in inputs:
        raise ValueError("This function expects right padding")
    return trunk(
        **inputs, attention_mask=torch.ones_like(inputs["input_ids"]), use_cache=False
    )


@torch.no_grad()
def encode(trunk, inputs, *, blocks=BLOCKS):
    """Stop exactly at the input to the adapted layers. No layer is reinitialized."""
    index = cut_index(trunk, blocks)
    if "attention_mask" in inputs or inputs["position_ids"].shape[0] != 4:
        raise ValueError("Use causal right padding for feature extraction")
    if trunk.training or any(p.requires_grad for p in trunk.parameters()):
        raise ValueError("Require a fully frozen feature extractor")

    class Captured(Exception):
        pass

    def save(layer, args, kwargs):
        if kwargs.get("attention_mask") is not None:
            raise ValueError("The cached suffix expects implicit causal attention")
        raise Captured(args[0])

    mark = trunk.language_model.layers[index].register_forward_pre_hook(
        save, with_kwargs=True
    )
    try:
        full(trunk, inputs)
    except Captured as rec:
        return rec.args[0].detach()
    finally:
        mark.remove()
    raise ValueError("Frozen trunk did not reach the training boundary")


def complete(trunk, states, positions, *, blocks=BLOCKS):
    """Run the true upper attention and MLP layers on a cached causal prefix."""
    lm = trunk.language_model
    k = cut_index(trunk, blocks)
    if states.ndim != 3 or positions.shape != (4, *states.shape[:2]):
        raise ValueError("Cached batch dimensions disagree")
    clock = torch.arange(states.shape[1], device=states.device)
    rotary = lm.rotary_emb(states, positions[1:])
    for i in range(k, len(lm.layers)):
        states = lm.layers[i](
            states,
            position_embeddings=rotary,
            position_ids=positions[0],
            attention_mask=None,
            use_cache=False,
            cache_position=clock,
        )
    return lm.norm(states)


def projector(trunk, x):
    return F.linear(x, trunk.language_model.embed_tokens.weight)


@torch.no_grad()
def targets(trunk, teacher):
    # The teacher sees the original question and source, never any answer positions.
    args, n, _ = prompt.batch(trunk, teacher, device=trunk.device)
    states = full(trunk, args).last_hidden_state
    return states[
        torch.arange(len(n), device=states.device),
        torch.as_tensor(n, device=states.device) - 1,
    ]


def next_input(mask, positions, values):
    b = mask.shape[0]
    if values.shape != (b, 1) or positions.shape[:2] != (4, b):
        raise ValueError("One recovered feedback symbol per batch row")
    step = positions[:, :, -1:] + 1
    extended = torch.cat([mask, mask.new_ones((b, 1))], 1)
    return dict(input_ids=values, attention_mask=extended, position_ids=step)


@torch.inference_mode()
def generate(
    trunk,
    queries,
    update=None,
    *,
    limit=128,
    before_feedback=None,
    intervene=None,
    inspect=None,
):
    """Unconstrained greedy visual spelling on a batch of independent questions.

    The two stops and ordinary content are the only legal output roles.
    Finished rows can stay in the tensor cache but receive no further actions.
    """
    if not 1 <= limit <= 1024 or not queries or trunk.training:
        raise ValueError("Use an evaluation model and a positive bounded horizon")
    pens = [
        Surface(
            before_feedback=None
            if before_feedback is None
            else lambda t, s, i=i: before_feedback(i, t, s),
            intervene=None
            if intervene is None
            else lambda t, p, m, i=i: intervene(i, t, p, m),
        )
        for i in range(len(queries))
    ]
    step, _, _ = prompt.batch(trunk, queries, device=trunk.device, pad_left=True)
    cache = None
    with update.apply_to(trunk) if update is not None else nullcontext():
        for t in range(limit):
            out = trunk(**step, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            hidden = out.last_hidden_state[:, -1]
            scores = projector(trunk, hidden).float()
            if inspect is not None:
                inspect(t, scores)
            host = scores.cpu().numpy()
            values = [
                p.step(row) if not p.closed else prompt.PAD
                for p, row in zip(pens, host, strict=True)
            ]
            if all(p.closed for p in pens):
                break
            step = next_input(
                step["attention_mask"],
                step["position_ids"],
                torch.tensor(values, device=trunk.device).unsqueeze(-1),
            )
            del out, hidden, scores
    return [p.finish() for p in pens]
