import numpy as np
import pytest
from research.quote_or_silence import grade as g, recount


def dataset(domain=None):
    rows = []
    for i in range(5):
        for missing in (False, True):
            for rep in range(1 + i % 2):
                d = {}
                for method in g.ARMS:
                    on = not missing if method == "separated" else True
                    d[method] = dict(
                        failure=None, accepted=on, exact=not missing, spelled=False
                    )
                rows.append(
                    dict(
                        kind="dev" if domain is None else "transfer",
                        domain=domain,
                        passage=str(i),
                        group=str(i),
                        language="en",
                        id=str(len(rows)),
                        absent=missing,
                        overlap={},
                        answers={"clean": d, "jpeg": d},
                    )
                )
    return rows


def test_release_and_paired_utility():
    data = dataset()
    result = g.assess(data, "en", 301)
    assert result["pairs"] == 7
    print1 = result["intervals"]["clean"]
    assert print1["methods"]["separated"]["utility"]["value"] == 1
    assert print1["methods"]["separated"]["balanced_spelling"]["value"] == 0.5
    assert print1["minus"]["confidence"]["utility"]["ci"] == [0.5, 0.5]
    assert print1["minus"]["confidence"]["both"]["ci"] == [1.0, 1.0]
    assert not result["passed"]
    bundle = dataset("news")
    report = g.assess(bundle, "transfer", 101)
    assert report["passed"]
    assert max(recount.answers_for(bundle, "transfer", report, 101)) == 0.0
    report["intervals"]["clean"]["methods"]["separated"]["utility"]["ci"] = [0, 0]
    with pytest.raises(AssertionError):
        recount.answers_for(bundle, "transfer", report, 101)


def test_unsupported_failure_and_grader():
    failure = g.grade(dict(failure="width"), None, None, [])[g.CANDIDATE]
    assert not g.stats.indicators(failure)["declined"]

    class Page:
        visible = {0, 1, 3, 4}

        def covered(self, _):
            return {0, 1}

    row = dict(
        failure=None, boxes=[], spelling="AC", decisions={k: True for k in g.ARMS}
    )
    y = g.grade(row, Page(), "AC AC", [[3, 5]])["always"]
    assert y["spelled"] and not y["exact"]


def test_rankings_and_caps():
    observed = []
    for i in range(5):
        for absent in (True, False):
            observed.append(
                dict(
                    language="zh",
                    domain="news" if i < 3 else "reviews",
                    page=i,
                    absent=absent,
                    capped=i == 0,
                    complete=i > 0,
                    reader=0.1,
                    general=1000 if i == 0 else 1,
                    reader_hit=not absent,
                    reader_no=absent,
                    reader_failed=False,
                    general_hit=i > 0 and not absent,
                    general_no=i > 0 and absent,
                    general_failed=False,
                    general_wide=False,
                )
            )
    out = g.speed_summary(observed, "zh", 302)
    assert max(recount.speed(observed, "zh", out, 302)) < 1e-12
    assert not out["passes"] and out["checks"]["quality"]
    assert out["full"]["ratio"]["value"] > 100 and out["uncapped"]["ratio"][
        "value"
    ] == pytest.approx(10)
    assert out["full"]["general"]["balanced"]["value"] == pytest.approx(0.8)
    ids, draws = g.resample(observed, 22, 302, stratify=True, group="page")
    assert (
        len(ids) == 5
        and np.all(draws[:, :3].sum(1) == 3)
        and np.all(draws[:, 3:].sum(1) == 2)
    )
