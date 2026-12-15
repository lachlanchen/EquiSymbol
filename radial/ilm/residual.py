"""Budget a correction of an existing pointer by the number of new scalars."""

from dataclasses import dataclass
from safetensors.torch import save
from .pointer_update import Relative, base
from .refinement import DENSE, WIDTH, KEY, Refinement, checked

GATE = 1 + WIDTH
COST = WIDTH + KEY
FULL = GATE + DENSE * COST


def rank_for(budget):
    """Number of extra directions that fit. The binary gate is always charged."""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < GATE:
        raise ValueError("Provide at least enough parameters for the gate")
    return min(DENSE, (budget - GATE) // COST)


def archive(head):
    """Only export new weights. Distinct names separate an update from a replacement."""
    return save(
        {
            ("residual_" + k if k in ("left", "right") else k): v.detach().cpu().contiguous()
            for k, v in head.arrays().items()
        }
    )


@dataclass(frozen=True)
class Correction(Relative):
    def __post_init__(self):
        Refinement.__post_init__(self)
        parent = Refinement(self.gate, self.offset, self.first, self.second)
        if parent.rank != DENSE:
            raise ValueError("This update is relative to the full original pointer")

    def export(self):
        return archive(self)


def bind(model, path, pin, *, budget=FULL):
    values = checked(path, pin)
    if set(values) != {"gate", "offset", "residual_left", "residual_right"}:
        raise ValueError("Missing residual factors")
    first, second = base(model)
    add = Correction(
        *(values[k].to(first.device) for k in ("gate", "offset", "residual_left", "residual_right")),
        first,
        second,
    )
    if add.rank > rank_for(budget):
        raise ValueError("The update exceeds the requested budget")
    return add
