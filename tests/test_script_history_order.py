"""Only integer identifiers enter the fixture."""

from copy import deepcopy
import pytest
from research.script_history.order import schedule


def paired():
    out = []
    for i, pool in enumerate(
        ["new", "sign", "new", "word", "new", "word", "sign", "new"] * 3
    ):
        p = {"rgb": str(i)}
        for local in [0, 1]:
            out.append(
                dict(
                    rank=str(i),
                    pool=pool,
                    j=1,
                    count=local,
                    ids=[1, 2],
                    planes=[{}, p] if local else [p],
                    y=[0, 1, 2],
                )
            )
    return out


def test_schedule():
    a = paired()
    b = deepcopy(a)
    for i in (1, 11, 17):
        b[i]["y"] = [0]
        b[i]["ids"] *= 600
    plan, x = schedule(a, 3)
    other, y = schedule(b, 3)
    assert (
        x["assignments"] == y["assignments"]
        and x["photographed"] == y["photographed"]
        and x["total"] != y["total"]
    )
    assert [sorted(i for g in s for i in g) for s in plan] == [
        sorted(i for g in s for i in g) for s in other
    ]
    b[1]["planes"][1] = {"rgb": "x"}
    with pytest.raises(ValueError):
        schedule(b, 3)
    with pytest.raises(ValueError):
        schedule(a[:-2], 3)
