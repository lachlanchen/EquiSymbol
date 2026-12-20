import pytest
from research.visual_prefill import fit as f


def test_ledger_checks_every_update():
    seq = sum(f.p.epochs(1024), [])
    for predictive in (True, False):
        arm = "anticipate" if predictive else "answer"
        rows = [
            dict(
                step=i + 1,
                k=i + 1,
                batch=b,
                requests=16,
                actions=72,
                lr=f.learn.rate(i + 1),
                norm=1.2,
                main=0.5,
                avg_token=0.42,
                extra=0.7 if predictive else None,
                correct=50 if predictive else None,
            )
            for i, b in enumerate(seq)
        ]
        f.check_steps(arm, rows, seq, [72] * 2048)
        r = f.totals(rows)
        assert r["first"]["requests"] == 16384 and r["second"][
            "per_action"
        ] == pytest.approx(0.42)
        assert ("hits" in r["end"]) == predictive
        for k, err in [
            ("main", float("nan")),
            ("k", 36),
            ("actions", 30),
            ("lr", 0.0),
            ("correct", 145),
            ("norm", -1),
        ]:
            bad = rows[:128]
            bad[74] = {**bad[74], k: err}
            with pytest.raises(ValueError):
                f.check_steps(arm, bad, seq, [72] * 2048)
