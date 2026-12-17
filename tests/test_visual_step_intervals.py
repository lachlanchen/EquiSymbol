"""Document-paired time ratios, matched answers and material differences."""

import numpy as np
from radial.stream_folio import Folio
from research.visual_steps import verify as v
from research.visual_steps.inputs import Request, ORDER


def test_same_draws_for_each_document_and_replica():
    docs = [
        Request("reading", str(j), c, t, "", b"", 48)
        for j, c in enumerate(("a", "a", "a", "b", "b"))
        for t in ("clean", "jpeg")
    ]
    table = {}
    for r in range(4):
        for version, bonus in zip(ORDER, (2, 1)):
            table[r, version] = [
                dict(elapsed=(i + 2) * [13, 1, 5, 3][r] * bonus) for i in range(len(docs))
            ]
    data = v.compare_time(docs, table, "reading", np.random.default_rng(v.SEED))
    assert data["ratio"] == 2 and data["interval"] == [2, 2] and data["faster"]
    assert data["calls"]["ordinary"]["documents"] == 5 and data["calls"]["ordinary"]["n"] == 10
    assert data["calls"]["ordinary"]["passes"] == [130, 650, 390]
    for r in range(1, 4):
        table[r, "recorded"][8]["elapsed"] = 1e4
        table[r, "recorded"][9]["elapsed"] = 1e4
    data = v.compare_time(docs, table, "reading", np.random.default_rng(v.SEED))
    assert data["interval"][0] < 1 and not data["lower_medians"] and not data["faster"]


def test_stop_and_spelling_are_distinct_from_image_and_float():
    source = Request("translation", "t", "en", "typed", "?", None, 4)

    def make(i, rev, drift=0, **fields):
        output = dict(
            action=[dict(verb=2)], places=[], ink=Folio(()).fingerprint, stop="eos", spelling=[]
        )
        return dict(
            case=source.identity(),
            sweep=i,
            implementation=rev,
            frames=[],
            fields=output | fields,
            scores=dict(event=[dict(logp=-1.0 + drift)], reading=[]),
            counts={},
        )

    table = {
        (0, "ordinary"): [make(0, "ordinary")],
        (0, "recorded"): [make(0, "recorded", 0.125)],
        (1, "recorded"): [make(1, "recorded", stop="limit")],
        (2, "ordinary"): [make(2, "ordinary", spelling=["!"])],
    }
    check, _ = v.compare(table, [source], {})
    assert check["recorded-0"]["discrete"] == 1
    assert check["recorded-0"]["maximum_on_equal"] == {"logp": 0.125}
    assert check["recorded-1"]["mismatch"] == {"stop": 1}
    assert check["ordinary-2"]["mismatch"] == {"spelling": 1}
