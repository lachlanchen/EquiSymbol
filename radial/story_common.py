"""Tied common-token exits with normalized conditional codes for the tail."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from radial.block import Block
from radial.story import CONTEXT, DEPTH, HEADS, RANK, SIZE, WIDTH

COMMON = 1024
GROUPS = (SIZE - COMMON) // 32


class CommonExitLM(nn.Module):
    arm = "common-exit"

    def __init__(self, layout):
        super().__init__()
        self.register_buffer("address", torch.as_tensor(layout).argsort(), persistent=False)
        self.pos = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*(Block(WIDTH, HEADS) for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(WIDTH)
        self.root = nn.Embedding(COMMON + GROUPS, WIDTH)
        self.root_bias = nn.Parameter(torch.zeros(COMMON + GROUPS))
        self.code = nn.Parameter(torch.empty(GROUPS, 32, RANK))
        self.slot = nn.Parameter(torch.empty(32, RANK))
        self.proj = nn.Linear(RANK, WIDTH, bias=False)
        self.local_bias = nn.Parameter(torch.zeros(GROUPS, 32))
        nn.init.normal_(self.pos.weight, std=.02)
        nn.init.normal_(self.root.weight, std=.02)
        nn.init.normal_(self.code, std=.05)
        nn.init.normal_(self.slot, std=.015)
        nn.init.normal_(self.proj.weight, std=.05)
        base = torch.zeros(COMMON + GROUPS)
        base[COMMON:] = math.log(32)
        self.register_buffer("base", base, persistent=False)

    @staticmethod
    def routes(addr):
        tail = (addr - COMMON).clamp_min(0)
        group = tail // 32
        root = torch.where(addr < COMMON, addr, COMMON + group)
        return root, group, tail % 32

    def hidden(self, ids):
        addr = self.address[ids]
        root, group, slot = self.routes(addr)
        addition = self.proj(self.code[group, slot] + self.slot[slot])
        embed = self.root(root) + addition * (addr >= COMMON).unsqueeze(-1)
        return self.norm(self.blocks(embed + self.pos(torch.arange(ids.shape[1], device=ids.device))))

    def root_scores(self, x):
        return F.linear(x, self.root.weight, self.root_bias + self.base)

    def losses(self, ids, targets):
        x = self.hidden(ids).flatten(0, 1)
        addr = self.address[targets].flatten()
        root, group, slot = self.routes(addr)
        loss = F.cross_entropy(self.root_scores(x).float(), root, reduction="none")
        indices = torch.where(addr >= COMMON)[0]
        g = group[indices]
        q = self.proj.weight.T
        query = F.linear(x[indices], q)
        scores = (self.code[g] @ query.unsqueeze(-1)).squeeze(-1) + F.linear(query, self.slot) + self.local_bias[g]
        extra = F.cross_entropy(scores.float(), slot[indices], reduction="none")
        return loss.index_add(0, indices, extra).reshape_as(targets)

    def next_logp(self, ids):
        x = self.hidden(ids)[:, -1, :]
        root = self.root_scores(x).float().log_softmax(-1)
        query = x @ self.proj.weight
        local = torch.einsum("br,gsr->bgs", query, self.code + self.slot) + self.local_bias
        tail = root[:, COMMON:, None] + local.float().log_softmax(-1)
        return torch.cat((root[:, :COMMON], tail.flatten(1)), dim=1)[:, self.address]
