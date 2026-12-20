from research.illustrated_guide import crossed


def test_address_does_not_explain_return():
    # Margins 4,-2,+2,-4. Correct addresses disagree with the returned
    # appearance for the two middle states.
    out = crossed.derive([[[1, 5], [5, 1]], [[3, 1], [1, 3]]])
    assert out["address"] == 1 and out["visual"] == 3 and out["interaction"] == 0
    assert out["matched"] == 8 and out["exchanged"] == -4
    assert out["matched_both"] and not out["exchanged_both"]
    same = crossed.derive([[[1, 5], [5, 1]]] * 2)
    assert same["visual"] == same["interaction"] == 0 and same["address"] == 4


def test_cancels_common_name_preference():
    a = crossed.contrasts(5, 3, -2, -6)
    b = crossed.contrasts(22, 20, 15, 11)
    for k in ("visual", "address", "interaction", "matched", "exchanged"):
        assert a[k] == b[k]
    assert a["matched_both"] and not b["matched_both"]
