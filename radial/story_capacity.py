"""Conventional tied output control with 416 hidden MLP units."""
from torch import nn
from radial.story import WIDTH, StoryLM

INNER=416


class CapacityFlat(StoryLM):
    def __init__(self,layout):
        super().__init__(layout,"flat")
        for block in self.blocks:
            block.ff=nn.Sequential(nn.Linear(WIDTH,INNER),nn.GELU(),nn.Linear(INNER,WIDTH))
        self.arm="flat"  # Parent's tied-flat loss and inference kernels.


