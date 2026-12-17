from types import SimpleNamespace

import numpy as np
import torch
import pytest

from . import grade, train


def test_fresh_parameter_budget_and_schedule():
    net, opt, init = train.fresh(torch.device("cpu"))
    assert init["total"] <= 21_275_320
    assert init["initial"] == train.signature(net)
    rates = [train.rate(k) for k in range(1, 8193)]
    assert max(rates) == train.PEAK and rates.index(max(rates)) == 409
    assert rates[-1] == pytest.approx(0.1 * train.PEAK)
    with pytest.raises(AssertionError):
        train.rate(0)


def test_reconstruct_question_relative_index():
    batch = SimpleNamespace(sizes=torch.tensor([[6, 12], [2, 21]]))
    examples = SimpleNamespace(sites=torch.tensor([96 * 4 + 13, 96 * 2 + 1]))
    ids = torch.tensor([1, 0])
    assert train.absolute_site(batch, examples, ids).tolist() == [96 * 8 + 1, 96 * 6 + 13]


def test_pairs_and_contrasts():
    def make(neg):
        return dict(
            group="one",
            absent=neg,
            answers={
                "view": {
                    k: dict(
                        accepted=not neg or k in ("always", "confidence", "broad"),
                        failure=None,
                        exact=not neg,
                        spelled=False,
                    )
                    for k in grade.ARMS
                }
            },
        )

    rows = [make(False), make(True)]
    result = grade.paired(rows, "view", {"one": 0}, np.ones((11, 1)), [rows])
    assert result["paired_minus"]["confidence"]["utility"]["value"] == 0.5
    assert result["paired_minus"]["confidence"]["pair"]["value"] == 1.0
    assert result["paired_minus"]["unseen"]["pair"]["value"] == 0.0
    assert result["unseen_minus_broad"]["utility"]["value"] == 0.5


def test_comparison_rules_and_control():
    def row(z):
        return dict(utility=dict(value=z, ci=[z, z]))

    def language(z):
        return dict(
            decisions={"ok": True},
            intervals={
                v: dict(paired_minus=dict(unseen=row(z)), unseen_minus_broad=row(0.25))
                for v in grade.VERSIONS
            },
        )

    blocks = dict(en=language(0.1), zh=language(0.0))
    checks = dict(counts_reproduced=True, requests=12, same_visible=12, same_confidence_action=12)
    repeated = dict(checks=256, same_decision=256, same_output=256)
    assert all(grade.recommendation(blocks, checks, repeated).values())
    repeated["same_output"] = 255
    assert not grade.recommendation(blocks, checks, repeated)["recommend"]
    blocks["zh"] = language(-0.01)
    out = grade.recommendation(blocks, checks, repeated)
    assert not out["pairing"] and out["question_exclusion"]
    checks["same_visible"] -= 1
    assert not grade.recommendation(blocks, checks, repeated)["compared"]
