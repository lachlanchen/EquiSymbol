from itertools import product
import numpy as np
from research import grade_stream_scroll as module


def test_article_resampling():
    seq = [21, 48, 21, 21, 99]
    records = [1, 0, -1, 1, 0]
    out = module.intervals(seq, {"a": records}, 191)["a"]
    random = np.random.default_rng(module.SEED)
    choice = [21, 48, 99]
    results = []
    for _ in range(191):
        drawn = [choice[i] for i in random.integers(3, size=3)]
        results.append(np.mean([v for d in drawn for t, v in zip(seq, records, strict=True) if t == d]))
    assert out["delta"] == 0.2
    np.testing.assert_allclose(out["ci"], np.quantile(results, [0.025, 0.975]))


def test_same_picture_outside_the_answer_paragraph():
    refs = []
    decisions = []
    for lang, i, role, view in product(
        ("en", "zh"), range(2), ("paragraph", "article"), ("intact", "erased")
    ):
        offset = 1000 if role == "article" else 0
        shared = dict(lang=lang, index=i, view=role, condition=view)
        x = offset + 2 * i
        refs.append(
            dict(
                **shared,
                doc=1,
                paragraph=0,
                paragraph_cells=6,
                publisher=str(i),
                offset=offset,
                all_widths=[[x, x + 1, "ink"]],
            )
        )
        arms = {}
        for a in module.ARMS:
            hit = (a in {"global", "aligned"} and view == "intact") or offset == 0
            start = x if hit else 0
            arms[a] = dict(left=start, right=start + 1, picture="ink")
        decisions.append(dict(**shared, sizes=[10, offset + 6], arms=arms, geometry=dict(shared=0)))
    data = module.linked(refs, decisions)
    res = module.result(data, True, reps=120)
    assert res["decisions"] == dict(calibration=True, extended=True)
    for lang in ("en", "zh"):
        group = res["panels"][lang + "_article"]
        assert group["counts"]["mean"]["other"] == 2 and group["counts"]["mean"]["exact"] == 0
        assert res["questions"][lang + "_article"]["counts"]["aligned"]["both"] == 1
    assert res["bilingual"]["article"]["counts"]["aligned"]["both"] == 2
    assert not module.result(data, False, reps=5)["decisions"]["extended"]
