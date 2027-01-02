"""Learn which visible cell identifies the row and what the question asks of it."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import torch
from torch import nn
from safetensors.torch import load
from . import pattern

ROOT = Path("models/reading-tables")
WIDTH = 32


def layer(d):
    return nn.Sequential(
        nn.Linear(d, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1, bias=False),
    )


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = layer(pattern.NP)
        self.null = nn.Parameter(torch.tensor(0.0))
        self.embedding = nn.Embedding(pattern.BINS, WIDTH, padding_idx=pattern.PAD)
        nn.init.normal_(self.embedding.weight, std=0.12)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.column = layer(pattern.NF + 4 * WIDTH)
        self.drop = nn.Dropout(0.08)

    def locate(self, features, mask):
        scores = self.key(features).squeeze(-1).masked_fill(~mask, -torch.inf)
        return torch.cat([self.null.expand(len(scores), 1), scores], -1)

    def pool(self, tokens):
        y = self.embedding(tokens).sum(-2)
        k = (tokens != pattern.PAD).sum(-1, keepdim=True)
        return self.drop(y / k.clamp(min=1).sqrt())

    def lookup(self, q, fields, numeric, mask):
        keys = self.pool(fields)
        query = self.pool(q)[:, None].expand_as(keys)
        joined = torch.cat(
            [numeric, query, keys, query * keys, torch.abs(query - keys)], dim=-1
        )
        return self.column(joined).squeeze(-1).masked_fill(~mask, -torch.inf)


@dataclass(frozen=True)
class Result:
    address: tuple | None
    reason: str
    witness: dict

    def interval(self, grid):
        if self.address is None:
            return None
        return grid.get(*self.address).span


def choice(z):
    p = z[0].double().softmax(-1)
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite selector probabilities")
    value, index = p.max(0)
    if int((p == value).sum()) != 1:
        return None, float(value)
    return int(index), float(value)


class Binding:
    def __init__(self, net):
        self.net = net.eval()

    @classmethod
    def load(cls, path=ROOT, expected=None):
        folder = Path(path)
        info = (folder / "model.json").read_bytes()
        if expected is not None and sha256(info).hexdigest() != expected:
            raise ValueError("Unknown selector release")
        meta = json.loads(info)
        data = (folder / "selector.safetensors").read_bytes()
        if sha256(data).hexdigest() != meta["weights"]:
            raise ValueError("Corrupt selector")
        with torch.random.fork_rng(devices=[]):
            net = Selector()
        net.load_state_dict(load(data), strict=True)
        if not all(torch.isfinite(t).all() for t in net.parameters()):
            raise ValueError("Invalid selector")
        return cls(net)

    @torch.inference_mode()
    def predict(self, grid, query):
        if not query.strip() or not pattern.clean(query):
            return Result(None, "unreadable_question", {})
        if not any(pattern.clean(x) for r in grid.strings for x in r):
            return Result(None, "unreadable_grid", {})
        state = pattern.locate(grid.strings, query)
        logits = self.net.locate(
            torch.from_numpy(state.features)[None],
            torch.ones((1, len(state.features)), dtype=torch.bool),
        )
        pos, mass = choice(logits)
        log = dict(key_probability=mass, candidates=len(state.indexes))
        if not pos:
            return Result(None, "no_key" if pos == 0 else "tied_key", log)
        row, key = state.indexes[pos - 1]
        spec = pattern.compare(state, pos - 1)
        log.update(key=(row, key), fragment=state.spans[pos - 1])
        fields = self.net.lookup(
            torch.tensor([spec.question]),
            torch.tensor([spec.headings]),
            torch.from_numpy(spec.features)[None],
            torch.ones((1, len(spec.features)), dtype=torch.bool),
        )
        best, mass = choice(fields)
        log["field_probability"] = mass
        if best is None:
            return Result(None, "tied_fields", log)
        index = spec.columns[best]
        target = grid.get(row, index)
        if not target.text.strip():
            return Result(None, "empty_cell", log)
        return Result((row, index), "selected", log)
