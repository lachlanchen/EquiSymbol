"""Optional differentiable objectives. Import this module only with the learn extra.

encode() and Document.fields() see all original glyphs. For masked predictions
use Document.inspect(). The target side is detached by the caller of align().
"""

from radial.ilm.grid import Grid, encode, interactions, project, align, pool
from .learning import learner, adapt, Learner, Pair, View

__all__ = [
    "Grid",
    "encode",
    "interactions",
    "project",
    "align",
    "pool",
    "learner",
    "adapt",
    "Learner",
    "Pair",
    "View",
]
