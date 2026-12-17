from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from equisymbol.article_scale import Articles, WIDTH, windows
from equisymbol.overlap_law import support

from . import emit, grade, verify


def test_independent_pools(monkeypatch):
    n, q = 2789, 211
    rng = np.random.default_rng(406)
    cuts = windows(n, q)
    data = rng.standard_normal((len(cuts), WIDTH)).astype("f4")
    v = rng.standard_normal(WIDTH) * 0.05
    scores = []
    for a, b in cuts:
        x = rng.normal(size=(b - a, 96)).astype("f4")
        x[~support(b - a)] = -np.inf
        scores.append(x)
    measured = Articles(range(n), q, {False: scores}, {False: data})

    def report(self, field, method):
        i, j, t = field.top(method)
        return dict(left=i, right=j, probability=t)

    monkeypatch.setattr(Articles, "report", report)
    with ZipFile(BytesIO(), "w") as z:
        a = emit.Archive(None, z, v)
        a.save = lambda response: response
        record = a.predictions(measured, False, "sample")
        assert max(verify.recount(record, n, q, z, v)) < 1e-11
        with pytest.raises(AssertionError):
            verify.recount(record, n, q, z, -v)
        record["answers"]["zero"]["probability"] = 2
        with pytest.raises(AssertionError):
            verify.recount(record, n, q, z, v)


def test_decision():
    def stats():
        return dict(
            primary=dict(documents=128, late=32),
            comparisons={"learned-" + m: dict(interval=[0.001, 0.04]) for _, m in grade.CONTRASTS},
            transfer_delta=-0.03,
        )

    keyed = {v: stats() for v in grade.p.VIEWS}
    x = grade.decision(keyed)
    assert x["use"] and x["improvement_over_overlap"]
    keyed["glyph"]["comparisons"]["learned-overlap"]["interval"][0] = -0.03
    x = grade.decision(keyed)
    assert x["use"] and not x["improvement_over_overlap"]
    keyed["glyph"]["comparisons"]["learned-zero"]["interval"][0] = 0.0
    assert not grade.decision(keyed)["use"]
