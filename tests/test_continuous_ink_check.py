from copy import deepcopy

from research.continuous_ink import check as c


def test_check_requires_every_length():
    cases = c.lengths()
    assert set(cases) >= set(range(128, 4097, 128)) | set(range(1, 4096, 128)) | set(
        range(64, 4096, 128)
    )
    records = [
        dict(
            n=n,
            count=2048,
            cap=c.fast.ceiling(n),
            errors=0,
            max_abs=0,
            padding_equal=True,
        )
        for n in cases
    ]
    assert c.certify(records)
    assert not c.certify(records[1:])
    for change in (
        dict(padding_equal=False),
        dict(errors=1),
        dict(max_abs=1e-6),
        dict(count=2047),
        dict(cap=129),
    ):
        rows = deepcopy(records)
        rows[0].update(change)
        assert not c.certify(rows)


def test_trial_requires_bit_identity():
    record = {
        arm: {
            "comparisons": {
                k: dict(
                    exact=True,
                    positions_equal=True,
                    comparisons=100,
                    n_same=100,
                    max_abs=0,
                )
                for k in ("city", "translate", "photo", "second")
            }
        }
        for arm in c.prior.ARMS
    }
    assert c.accepted(record)
    assert not c.accepted({})
    for mutation in (
        dict(exact=False),
        dict(n_same=99),
        dict(max_abs=1e-8),
        dict(positions_equal=False),
    ):
        rows = deepcopy(record)
        rows["predict"]["comparisons"]["photo"].update(mutation)
        assert not c.accepted(rows)
