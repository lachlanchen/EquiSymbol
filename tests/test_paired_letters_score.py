import copy
import numpy as np
from research.paired_letters import result as r, recount as rc


def test_conjunctions_and_survival_of_mixed_signs():
    for expected in (True, False):
        rows = {}
        for k in ["dev_sans", "dev_serif", "out_sans", "out_serif"]:
            rows[k] = dict(
                limits={
                    a + "-" + b + suffix: [0.02, 0.009, 0.03]
                    for a, b in r.CONTRASTS
                    for suffix in ("", "/letters", "/choices")
                },
                methods={"mixture": {"letters": 101}, "old_mixture": {"letters": 100}},
            )
        params = dict(binding=9, table=40)
        if not expected:
            rows["out_sans"]["limits"]["binding-base"][1] = 0.0
        assert r.decision(rows, params) == rc.decide(rows, params)
        assert r.decision(rows, params)["primary"] == expected
        assert r.decision(rows, params)["offer"] == expected
        broken = copy.deepcopy(rows)
        broken["out_serif"]["limits"]["binding-old_table"][1] = -0.02
        assert not r.decision(broken, params)["parameters"]
        assert not rc.decide(broken, params)["offer"]
        rows["dev_sans"]["limits"]["mixture-old_mixture/letters"][0] = -0.01
        rows["dev_sans"]["methods"]["mixture"]["letters"] = 99
        assert not r.decision(rows, params)["deployment"]
        assert r.decision(rows, params) == rc.decide(rows, params)


def test_log_identity_ignores_unseen():
    values = np.full((5, 12), -2.3)
    values[:, [2, 6]] += 0.01
    values[3, :] = -np.inf
    details = np.zeros((5, 2, 6))
    details[:, :, 0] = 0.01
    check = r.pooling(values, details)
    assert check["supported"] == 4 and check["unsupported"] == 1
    assert check["updated"]["max_discrepancy"] < 1.0e-10
