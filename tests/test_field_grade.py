"""Distinguish a matching string from the local evidence for that answer."""

import numpy as np

from research.printed_fields import grade as g


def test_agreement_needs_both_boxes():
    target = dict(
        page=7,
        box=[0.1, 0.1, 0.3, 0.4],
        tag=[0.5, 0.1, 0.7, 0.4],
        word="letter",
        code="14",
    )
    predicted = dict(sheet=7, head=[10, 10, 30, 40], tag=[50, 10, 70, 40])
    base = dict(
        entry=predicted, stop="complete", reading="letter", status="ready", value="14"
    )

    def eval_at(record):
        return g.native_stats(record, target, (100, 100), True)

    a = eval_at(base)
    assert a["grounded"] and a["positioned"] and a["box"] == a["label_overlap"] == 1.0
    b = eval_at(dict(base, entry=dict(predicted, head=[65, 52, 75, 59])))
    assert not b["grounded"] and b["wrong_head"] and b["answer"] and b["label"]
    c = eval_at(dict(base, entry=dict(predicted, sheet=6)))
    assert c["answer"] and c["wrong_page"] and not c["grounded"] and not c["label"]
    d = eval_at(
        dict(
            base,
            stop="empty",
            value=None,
            status="no_label",
            entry=dict(predicted, tag=None),
        )
    )
    assert d["blank"] and d["missing"] and not d["grounded"] and d["head"]


def test_unaltered_final_answer():
    assert g.normalize("[ o e ]") == "OE"
    assert g.normalize("１３") != "13"
    assert g.normalize("c. 13") != "13"
    assert g.normalize("[13") != "13"
    assert g.normalize("1412") != "14"
    for complete in (True, False):
        r = dict(
            status="recorded",
            seconds=0.04,
            call=dict(
                record=dict(
                    answer=dict(
                        valid=complete,
                        stop="stop" if complete else "cap",
                        text="[ 19 ]",
                    )
                )
            ),
        )
        s = g.wide_stats(r, dict(code="19"))
        assert s["answer"] == complete and not s["literal"]
        assert s["cap"] != complete and s["blank"] != complete


def test_resample_pages():
    group = np.array([1.0, 0.5, 0.0, 0.5])
    draws = g.samples(4)
    assert np.array_equal(
        draws, np.random.default_rng(512129).integers(0, 4, (10000, 4))
    )
    result = g.paired(group, group, draws)
    assert all(v == 0 for v in result.values())
    r = g.paired(np.ones(4), np.zeros(4), draws)
    assert r == dict(difference=1.0, lower=1.0, upper=1.0, gains=4, losses=0)
