"""Standalone shared-depth language models for the tenfold parameter study."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from radial.block import Block
from radial.story_common import COMMON, GROUPS, SIZE, CommonExitLM

WIDTH, RANK, DEPTH = 192, 32, 6


class TenfoldLM(CommonExitLM):
    def __init__(self, layout, arm="tenfold"):
        nn.Module.__init__(self)
        self.arm = arm
        self.register_buffer("address", torch.as_tensor(layout).argsort(), persistent=False)
        self.pos = nn.Embedding(256, WIDTH)
        self.depth = nn.Embedding(DEPTH, WIDTH)
        self.blocks = nn.ModuleList([Block(WIDTH, 3) for _ in range(2)])
        for block in self.blocks:
            block.ff = nn.Sequential(nn.Linear(WIDTH, 256), nn.GELU(), nn.Linear(256, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        if arm == "tenfold":
            self.root = nn.Embedding(COMMON + GROUPS, WIDTH)
            self.code = nn.Parameter(torch.empty(GROUPS, 32, RANK))
            self.slot = nn.Parameter(torch.empty(32, RANK))
            self.proj = nn.Linear(RANK, WIDTH, bias=False)
            self.local_bias = nn.Parameter(torch.zeros(GROUPS, 32))
            self.root_bias = nn.Parameter(torch.zeros(COMMON + GROUPS))
            base = torch.zeros(COMMON + GROUPS)
            base[COMMON:] = math.log(32)
            self.register_buffer("base", base, persistent=False)
            nn.init.normal_(self.code, std=.05)
            nn.init.normal_(self.slot, std=.015)
            nn.init.normal_(self.proj.weight, std=.05)
        elif arm == "tenfold-flat":
            radial_head = (COMMON + GROUPS)*(WIDTH + 1) + GROUPS*32*(RANK + 1) + (32+WIDTH)*RANK
            rank = round(radial_head / (SIZE+WIDTH))
            self.embedding = nn.Embedding(SIZE, rank)
            self.proj = nn.Linear(rank, WIDTH, bias=False)
            nn.init.normal_(self.proj.weight, std=.06)
        else:
            raise ValueError(arm)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=.02)

    def hidden(self, ids):
        if self.arm == "tenfold-flat":
            x = self.proj(self.embedding(ids))
        else:
            addr = self.address[ids]
            root, group, slot = self.routes(addr)
            x = self.root(root) + self.proj(self.code[group, slot] + self.slot[slot]) * (addr >= COMMON).unsqueeze(-1)
        x = x + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for i in range(DEPTH):
            x = self.blocks[i % 2](x + self.depth.weight[i])
        return self.norm(x)

    def flat_scores(self, hidden):
        return F.linear(hidden @ self.proj.weight, self.embedding.weight)

    def losses(self, ids, targets):
        if self.arm == "tenfold-flat":
            scores = self.flat_scores(self.hidden(ids)).float()
            return F.cross_entropy(scores.flatten(0,1), targets.flatten(), reduction="none").reshape_as(targets)
        return super().losses(ids, targets)

    def next_logp(self, ids):
        if self.arm == "tenfold-flat":
            return self.flat_scores(self.hidden(ids)[:, -1]).float().log_softmax(-1)
        return super().next_logp(ids)
