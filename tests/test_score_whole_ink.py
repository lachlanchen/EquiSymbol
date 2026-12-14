"""Clustered controls for grading stored replies. No reference corpus is loaded."""

from copy import deepcopy
import pytest
from research import score_stream_whole_ink as score


def rows():
    result = []
    for language in ("en", "zh"):
        for source in ("opus", "flores"):
            for i in range(8):
                grades = {}
                for key in (*score.CANDIDATES, *score.REFERENCES):
                    ok = (key in score.CANDIDATES) and i >= 1
                    value = 0.8 if key in score.CANDIDATES else 0.4
                    grades[key] = dict(
                        chrf=value, wrong=0.2, valid=1, eos=int(ok), ended_chrf=value * ok
                    )
                result.append(dict(task="translate", tag=language + "/" + source, unit=i, grades=grades))
    return result


def test_grouping_and_stops():
    r = rows()
    metrics = score.translation(r, "whole")
    assert metrics["en"]["valid_end"] == 14 and metrics["zh"]["n"] == 16
    assert metrics["all"]["paired"]["exchanged"]["units"] == 16
    assert metrics["all"]["paired"]["exchanged"]["delta"] == pytest.approx(0.525)
    assert score.summarize(r)["scores"]["whole"]["ended_chrf"] == pytest.approx(0.7)
    r[0]["grades"]["whole"]["ended_chrf"] = 0.9
    with pytest.raises(AssertionError):
        score.translation(r, "whole")


def test_inferiority_on_one_collection_stops_decision():
    r = rows()
    contrast = score.translation(r, "whole")
    runs = {}
    for task in ("mlqa", "articles", "numbers", "mgsm", "xquad"):
        runs[task] = {}
        for lang in ("en", "zh"):
            tag = lang + ("/intact" if task in ("mlqa", "articles") else "")
            g = dict(interval=[0.0, 0.0])
            runs[task][tag] = dict(changes={"whole-tied/teacher": dict(main=g, exact=g)})
    verdict = score.criteria(contrast, runs, "whole")
    assert not verdict["pass_all"] and not verdict["checks"]["ending"]
    changed = deepcopy(contrast)
    changed["all"]["valid_end"] = 29
    assert score.criteria(changed, runs, "whole")["pass_all"]
    runs["xquad"]["en"]["changes"]["whole-tied/teacher"]["exact"]["interval"][0] = -0.03
    assert not score.criteria(changed, runs, "whole")["pass_all"]


def test_opaque_controls_do_not_require_assistant():
    assert ("whole", "assistant") not in score.comparisons(
        ["whole", "whole/unique", "tied", "tied/teacher", "full"]
    )
    with pytest.raises(ValueError, match="missing"):
        score.comparisons(["whole", "tied", "full"])
