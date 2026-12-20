from collections import Counter
import pytest

from research.linked_pages import fit, freeze


def test_rehearsal_uses_every_batch_once():
    plan = fit.sequence(512, range(2048))
    assert len(plan) == 2048
    assert Counter(j for old, j in plan if old) == {i: 2 for i in range(512)}
    assert [j for new, j in plan if not new] == list(range(1024))
    assert all(plan[j][0] == (j % 2 == 0) for j in range(2048))
    with pytest.raises(ValueError):
        fit.sequence(512, range(1023))


def test_nonzero_predictive_target_on_past_batch_fails_audit():
    plan = fit.sequence(64, range(128))
    rows = []
    for i, (new, j) in enumerate(plan[:2], 1):
        rows.append(
            dict(
                step=i,
                new=new,
                source_step=j,
                lr=fit.loss.lr(i, len(plan)),
                n=16,
                labels=48,
                norm=0.6,
                ce=1,
                interaction=float(new),
                target_norm2=float(new),
                prediction_norm2=0.0,
                dot=0.0,
                per_action=1.0,
            )
        )
    fit.audit(rows, plan)
    rows[1]["target_norm2"] = 0.1
    with pytest.raises(ValueError):
        fit.audit(rows, plan)


def test_incomplete_group_rejected_without_model():
    with pytest.raises(ValueError):
        freeze.states(None, None, [0, 1, 2])
