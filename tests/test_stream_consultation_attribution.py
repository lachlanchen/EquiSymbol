import numpy as np
from research.measure_stream_consultation import compose, times


def test_addresses_only_affect_qualified_replies():
    shape = (2, 2, 2)
    native = np.array([1, 1, 0, 1, 0, 1, 1, 1], bool).reshape(shape)
    large = np.array([0, 1, 1, 1, 1, 1, 0, 1], bool).reshape(shape)
    writer = np.array([1, 1, 1, 1, 0, 0, 1, 1], bool).reshape(shape)
    draws = np.random.default_rng(1).integers(2, size=(10000, 2))
    v = compose(dict(compact=native, common=large), writer, draws)
    assert v["attribution"]["compact"]["en"]["both_orders"] == dict(
        n=2,
        complete=1,
        address_only_failure=0,
        writing_only_failure=0,
        joint_failure=1,
        ideal_address=1,
        addressed=1,
    )
    assert v["compact_minus_common"]["en"]["delta"] == 0.5
    assert v["compact_minus_common"]["zh"]["delta"] == 0.0
    assert v["compact_minus_common"]["both_languages"]["delta"] == 0.0


def test_costs_and_no_fallback():
    assert times([])["tokens"] == 0
    card = times(
        [
            dict(actions=[1, 2], stop="eos", seconds=2.0),
            dict(actions=[1, 2, 3, 4], stop="cap", seconds=4.0),
        ]
    )
    assert card["tokens"] == 6 and card["stops"] == dict(eos=1, cap=1)
    assert card["seconds_p05_p50_p95"][1] == 3.0
