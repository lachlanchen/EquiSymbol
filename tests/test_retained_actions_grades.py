"""All retention floors are simultaneous, and ties do not suffice."""

from copy import deepcopy
import numpy as np
from research.retained_actions import grade, verify, study as s


def test_compare_and_gate():
    # One exact answer per group of four for the incoming model.
    attempts = []
    for i in range(80):
        fields = {}
        for arm in s.ARMS:
            right = int(arm != "incoming" or i % 4 == 0)
            score = dict(
                first=right,
                via=right,
                direct=0,
                exchanged=0,
                both=right,
                changed=right,
                bypassed=0,
                first_accept=1,
                second_accept=1,
            )
            fields[arm] = dict(
                score=score, actions={k: "quote" for k in grade.link.PROBES}
            )
        for mode in grade.link.VIEWS:
            attempts.append(dict(i=i, structured=i % 5 != 0, view=mode, fields=fields))
    draws = np.random.default_rng(30270422).integers(40, size=(10000, 40))
    scores = {
        mode: grade.compare([x for x in attempts if x["view"] == mode], draws)
        for mode in grade.link.VIEWS
    }
    assert verify.checked(scores, attempts) == 64
    prior = {
        g: dict(n=n, **{k: dict(hit=m, quote=q) for k in s.ARMS})
        for g, n, m, q in [
            ("en", 256, 105, 40),
            ("zh", 248, 189, 80),
            ("switch", 1152, 991, 0),
        ]
    }
    comp = deepcopy(scores["pictured"]["contrasts"])

    def check(want):
        assert (
            grade.decision(comp, prior)["choice"] == verify.choose(comp, prior) == want
        )

    check("preserve")
    prior["en"]["preserve"]["quote"] = 36
    check("third_preserve")
    prior["switch"]["third_preserve"]["hit"] = 956
    check("third_separate")
    comp["third_separate_incoming_both"]["adjusted"][0] = 0.0
    check("incoming")
    prior["switch"]["third_preserve"]["hit"] = 957
    check("third_preserve")
    prior["en"]["preserve"]["quote"] = 37
    prior["zh"]["preserve"]["hit"] = 182
    check("preserve")
    prior["zh"]["preserve"]["hit"] = 181
    check("third_preserve")
