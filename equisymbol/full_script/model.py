"""An auxiliary tied table beside a single frozen backbone.

The full camera's additional addresses fit between the previous output end
and the input-only tail. Neither the original embeddings nor the transformer
are cloned. Both heads share the active question update and KV geometry.
"""

from dataclasses import replace
import json
from safetensors import safe_open
import torch
from torch.nn import functional as F
from equisymbol.phrase_ink import restore, alphabet as language
from equisymbol.following_ink.model import Writer


@torch.no_grad()
def additional(old, new, device, root=language.DIRECTORY):
    seeds = new.abc.seeds[old.abc.count : new.abc.count]
    name = "model.embed_tokens.weight"
    index = json.loads(
        restore.check(
            root / "model.safetensors.index.json", language.INDEX
        ).read_bytes()
    )
    shard = index["weight_map"][name]
    path = restore.check(root / shard, restore.WEIGHTS[shard])
    ids = sorted({k for s in seeds for k in s})
    with safe_open(path, framework="pt", device="cpu") as bank:
        # Read only rows which occur in the new visual table. The source
        # projection is immutable and checked in full before indexing.
        table = bank.get_tensor(name)
        if table.dtype != torch.bfloat16 or table.shape != (151936, 2560):
            raise ValueError("Unexpected source rows")
        selected = table.index_select(0, torch.tensor(ids))
    address = {k: j for j, k in enumerate(ids)}
    segments = torch.tensor([address[k] for s in seeds for k in s])
    lengths = torch.tensor([len(s) for s in seeds])
    offsets = F.pad(lengths.cumsum(0)[:-1], (1, 0))
    rows = F.embedding_bag(segments, selected.float(), offsets, mode="mean").bfloat16()
    direct = torch.stack(
        [selected[[address[k] for k in s]].float().mean(0) for s in seeds]
    ).bfloat16()
    if not torch.equal(direct, rows) or not torch.isfinite(rows).all():
        raise ValueError("Inconsistent inherited rows")
    return rows.to(device)


class Extension:
    """The public hidden-state operation is the original one."""

    hidden = Writer.hidden

    def __init__(self, body, addition):
        a = body.shape
        if (
            addition.dtype != body.embedding.weight.dtype
            or addition.device != body.output.device
            or addition.ndim != 2
            or addition.shape[1] != a.width
            or not len(addition)
        ):
            raise ValueError("Unexpected auxiliary head")
        self.rows = addition
        self.body = body
        self.shape = replace(
            a, choices=a.choices + len(addition), rows=a.rows + len(addition)
        )
        self.layers = body.layers
        self.output = body.output
        self.cosine, self.sine = body.cosine, body.sine

    def embedding(self, ids):
        count = self.body.shape.choices
        # Relative IDs between the old action end and the new one use the
        # extension. Input-only rows after that point retain their old values.
        r = ids - count
        main = torch.where(r >= len(self.rows), ids - len(self.rows), ids)
        take = (r >= 0) & (r < len(self.rows))
        base = self.body.embedding(main.masked_fill(take, 0))
        ext = F.embedding(r.masked_fill(~take, 0), self.rows)
        return torch.where(take.unsqueeze(-1), ext, base)

    def head(self, h):
        return torch.cat((self.body.head(h), F.linear(h, self.rows)), dim=-1)

    @classmethod
    def install(cls, old, new, body):
        if (
            body.shape.choices != old.abc.count
            or body.shape.rows != old.abc.width
            or new.abc.paths[: old.abc.count] != old.abc.paths
        ):
            raise ValueError("Vocabulary does not match the existing model")
        expansion = cls(body, additional(old, new, body.output.device))
        if expansion.shape.rows != new.abc.width:
            raise ValueError("Unassigned input rows")
        return expansion
