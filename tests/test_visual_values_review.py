"""Measured fields and decision tests from synthetic records only."""

from itertools import combinations
import pytest
import torch
from research.visual_values import grade, recount, replay


@pytest.mark.parametrize("arm", ["level", "detail"])
def test_single_head_and_roundoff(arm):
    data = torch.tensor([[[1.0, 3.0], [3.0, 1.0]]], dtype=torch.float64)
    if arm == "detail":
        data -= data.mean(1, keepdim=True)
    pooled = torch.tensor([[0.3, 0.3]], dtype=torch.float64)
    rounded = data + torch.tensor([[[0.25, 0], [0, 0]]])
    result = replay.effect(arm, pooled, data, data, rounded)[0]
    assert result[7].item() == pytest.approx(0.075)
    if arm == "detail":
        assert result[0] == result[1] == result[4] == 0
        assert result[3].item() == pytest.approx(0.075)
        tilted = torch.tensor([[0.1, 0.9]], dtype=torch.float64)
        sharp = replay.effect(arm, tilted, data, data, data)[0]
        assert sharp[0].item() == pytest.approx(sharp[1].item())
        with pytest.raises(AssertionError):
            replay.effect(arm, pooled, rounded, data, rounded)
    else:
        assert result[0] > 0 and result[4] > 0


def tab():
    def make():
        p = {}
        for a, b in combinations(grade.ORDER, 2):
            for v in ("photograph", "typed"):
                p[f"{b}-{a}/{v}"] = {"lower": 0.01, "upper": 0.1}
        for k in grade.ORDER:
            p[k + "/photograph-replacement"] = {"lower": 0.02, "upper": 0.1}
        return dict(paired=p)

    return dict(
        transfer=make(),
        retention={
            k: make() for k in ("reading", "book", "wmt22/en-zh", "wmt22/zh-en")
        },
    )


def test_thresholds():
    data = tab()

    def verify():
        data["decision"] = grade.decisions(data)
        recount.rules(data)
        return data["decision"]

    r = verify()
    assert r["detail_over_level"] and r["readers"]["detail"]["passed"]
    data["transfer"]["paired"]["detail-level/photograph"]["lower"] = 0
    data["retention"]["book"]["paired"]["detail-original/photograph"]["lower"] = 0
    data["retention"]["wmt22/en-zh"]["paired"]["level-original/photograph"][
        "lower"
    ] = -0.02
    r = verify()
    assert not r["detail_over_level"] and not r["level_over_detail"]
    assert not any(row["passed"] for row in r["readers"].values())
    r["readers"]["detail"]["passed"] = True
    with pytest.raises(ArithmeticError):
        recount.rules(data)
