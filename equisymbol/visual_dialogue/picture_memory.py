"""One retained page and many independent questions.

The split follows the complete first image. Compute spatial and temporal
addresses from each *full* prompt. Only the question states are computed
again. This local object belongs to one fixed evaluation model, including
its attached update, for the duration of a request.
"""

from dataclasses import dataclass
import torch

from . import prompt


def boundary(request):
    if not request.planes:
        raise ValueError("No page")
    first = request.ids.index(prompt.IMAGE_ID)
    end = first + request.planes[0].length
    if (
        request.ids[first:end] != (prompt.IMAGE_ID,) * (end - first)
        or end + 1 >= len(request.ids)
        or request.ids[end] == prompt.IMAGE_ID
    ):
        raise ValueError("The first photograph must be a single complete block")
    return end + 1


def expand(layers, n):
    from transformers import DynamicCache

    if not n or not layers:
        raise ValueError("No questions or no causal memory")
    # Expanding creates a read-only view. Growth takes place by concatenating
    # into fresh branch tensors. Never mutate the shared keys or values.
    return DynamicCache(
        ddp_cache_data=[
            (k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in layers
        ]
    )


@dataclass(frozen=True)
class Reading:
    logits: torch.Tensor
    lengths: tuple[int, ...]
    positions: int
    visual: int
    reused: int


def finish(model, states, lengths, planes, reused):
    n = states.shape[0]
    if len(lengths) != n or min(lengths) < 1:
        raise ValueError("Expected one prediction point per question")
    which = torch.tensor(lengths, device=states.device) - 1
    read = states[torch.arange(n, device=states.device), which]
    return Reading(
        model.lm_head(read).float(),
        tuple(lengths),
        int(n * states.shape[1]),
        sum(p.length for p in planes),
        reused,
    )


@torch.no_grad()
def singleton(model, request):
    """Full contiguous pass with the original untied vocabulary head."""
    args, n, _ = prompt.batch(model.model, [request], device=model.device)
    out = model.model(
        **args, attention_mask=torch.ones_like(args["input_ids"]), use_cache=False
    )
    return finish(model, out.last_hidden_state, n, request.planes, 0)


def coordinates(trunk, requests):
    lens = tuple(len(r.ids) for r in requests)
    ids = torch.full((len(requests), max(lens)), prompt.PAD, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, req in enumerate(requests):
        ids[i, : lens[i]] = torch.tensor(req.ids)
        mask[i, : lens[i]] = 1
    grid = torch.tensor([p.grid for req in requests for p in req.planes])
    pos, _ = prompt.positions(trunk, ids, mask, grid)
    return ids, pos, lens


class PictureMemory:
    """Keep exact input addresses and frozen key/value buffers for one page."""

    @torch.no_grad()
    def __init__(self, model, example):
        if model.training:
            raise ValueError("Use a frozen model in evaluation mode")
        self.model = model
        self.page = example.planes[0] if example.planes else None
        self.size = boundary(example)
        self.ids = example.ids[: self.size]
        head = prompt.Prompt(self.ids, (self.page,))
        args, _, _ = prompt.batch(model.model, [head], device=model.device)
        self.positions = args["position_ids"].cpu()
        out = model.model(
            **args, attention_mask=torch.ones_like(args["input_ids"]), use_cache=True
        )
        cache = out.past_key_values
        self.layers = tuple((layer.keys, layer.values) for layer in cache.layers)
        if not self.layers or any(
            t.ndim != 4 or t.shape[0] != 1 or t.shape[-2] != self.size
            for pair in self.layers
            for t in pair
        ):
            raise ValueError("Requires full causal page memory")
        self.bytes = sum(
            t.numel() * t.element_size() for pair in self.layers for t in pair
        )

    def batch(self, requests):
        if self.model.training or not requests:
            raise ValueError("Provide questions under the original model")
        cut = self.size
        if any(
            req.planes[0] is not self.page
            or req.ids[:cut] != self.ids
            or boundary(req) != cut
            for req in requests
        ):
            raise ValueError("Request refers to a different page or role")
        ids, pos, lens = coordinates(self.model.model, requests)
        if not torch.equal(pos[:, :, :cut], self.positions.expand(-1, len(lens), -1)):
            raise ValueError("A shared image must have identical coordinates")
        # Right padding lies strictly beyond the last queried position.
        # Supply the full attention mask including cached positions.
        target = self.model.device
        kw = dict(
            input_ids=ids[:, cut:].contiguous().to(target),
            position_ids=pos[:, :, cut:].contiguous().to(target),
            attention_mask=torch.ones_like(ids, device=target),
            cache_position=torch.arange(cut, ids.shape[1], device=target),
        )
        planes = [p for req in requests for p in req.planes[1:]]
        if planes:
            kw.update(
                pixel_values=torch.cat([p.values for p in planes]).to(target),
                image_grid_thw=torch.tensor([p.grid for p in planes], device=target),
            )
        return kw, tuple(v - cut for v in lens), planes

    @torch.no_grad()
    def read(self, requests):
        kw, lengths, planes = self.batch(requests)
        cache = expand(self.layers, len(requests))
        out = self.model.model(**kw, use_cache=True, past_key_values=cache)
        return finish(
            self.model,
            out.last_hidden_state,
            lengths,
            planes,
            self.size * len(requests),
        )
