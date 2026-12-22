"""Apply the frozen two-channel reader without any reference spelling or region."""

from __future__ import annotations
from equisymbol.visual_dialogue import fallible_writing as rule

ARMS = (
    "return",
    "constant",
    "combined",
    "map",
    "exchanged",
    "compose",
    "always_map",
    "always_combined",
    "always_return",
)


def read(fields, other, t, constant, answer, end, local):
    """For the last three controls, prefer a complete available site reading."""
    sites = dict(
        combined=fields.locate(0),
        map=fields.locate(rule.LEVELS),
        constant=fields.constant().locate(constant),
        exchanged=other.locate(t),
    )
    sites["return"] = fields.locate(t)
    out = {k: (i, False) for k, i in sites.items()}
    out["compose"] = rule.compose(fields, t, answer, end, local)
    for k in ("map", "combined", "return"):
        i = sites[k]
        take = local is not None and rule.alternative(answer, end, local[i])
        out["always_" + k] = (i, take)
    assert set(out) == set(ARMS)
    return out
