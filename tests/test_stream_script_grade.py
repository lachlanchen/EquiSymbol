import copy
import numpy as np
from research import grade_stream_script_ink as tally


def test_simultaneous_requirements():
    a, b = tally.NEW
    one = {"edited": {"correct": 62, "all": 80}, "unaffected": {"correct": 18, "all": 20}}
    pair = dict(
        readers={k: copy.deepcopy(one) for k in tally.EYES},
        gains={
            m: {
                k: {"edited": {"lower": 0.01}, "native": {"lower": 0.00, "mean": 0.01}}
                for k in tally.EYES
            }
            for m in (a, b)
        },
    )
    chart = {lang: {v: copy.deepcopy(pair) for v in ("matched", "mixed")} for lang in ("en", "zh")}
    methods = dict(
        readers={k: {"accuracy": 0.7 if k == a else 0.69 if k == b else 0.3} for k in tally.EYES}
    )
    alone = {k: copy.deepcopy(methods) for k in ("history", "EMNIST")}
    params = {"dense": {"total": 4100}, "field": {"total": 2000}}

    def choose():
        return tally.decide(chart, alone, params)

    assert choose()["option"] == b and not choose()["readers"][b]["answer"]
    chart["zh"]["matched"]["gains"][b]["field"]["edited"]["lower"] = 0.0
    assert choose()["option"] == a
    chart["en"]["mixed"]["readers"][a]["edited"]["correct"] = 60
    assert choose()["option"] is None
    alone["history"]["readers"][b]["accuracy"] = 0.65
    assert not choose()["economical"]
    result = tally.delta(np.zeros(5), np.ones(5))
    assert result["lower"] == result["upper"] == result["mean"] == -1
