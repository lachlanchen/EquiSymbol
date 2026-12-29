from collections import Counter
import numpy as np
from research.paired_support import fit, study, seal, grade, check


def test_repeated_exposures_and_page_pairs():
    page = np.repeat(np.arange(76), 3)
    lang = page % 2
    truth = np.arange(len(page)) % 3
    use = np.arange(18, len(page))
    x, stats = fit.schedule(lang, truth, page, use, 16)
    y, control = fit.schedule(lang, truth, page, use, 16)
    assert np.array_equal(x, y) and stats == control
    assert x.min() >= 18 and x.shape == (16, 256)
    assert np.array_equal(page[x[:, 128:192]], page[x[:, 192:]])
    for row in x:
        values = Counter(zip(lang[row[:128]], truth[row[:128]] == 2))
        assert sorted(values.values()) == [32] * 4
    assert sum(p["distinct"] for p in stats["paired"].values()) == 70


def test_archive_ids_and_tie_decisions():
    values = [2.0, 0.9, 0.5, 0.0, 0.0]
    cuts = [dict(threshold=1.5), dict(threshold=5.0)]
    expected = study.model.release(values, cuts)
    assert seal.decision(values, cuts) == expected and expected["accepted"]
    case = dict(
        id="a",
        view="clean",
        failure=None,
        decision=dict(single=expected, paired=expected),
    )
    old = dict(
        scores=dict(confidence=0.3, separated=0.5),
        decisions=dict(confidence=True, separated=False),
    )
    action = seal.commands(case, old, dict(confidence=cuts, separated=cuts))
    assert action["flags"]["confidence"] and not action["flags"]["confidence_cal"]
    assert action["flags"]["paired"] and not action["flags"]["decline"]


def test_fold_recount():
    rows = []
    for i in range(10):
        flag = i % 2
        accepts = {
            k: (k == "always" or (not flag and k != "decline")) for k in seal.POLICIES
        }
        a = dict(exact=not flag, spelled=not flag, accepted=accepts, failure=None)
        rows.append(
            dict(
                kind="dev",
                language="en",
                group="abc" + str(i // 4),
                id=str(i),
                passage=str(i // 2),
                absent=bool(flag),
                answers={"clean": a},
            )
        )
    idx, draw = grade.ref.resample(rows, grade.ref.SEEDS["en"], 10000)
    pairs = grade.stats.pairings(rows)
    group = grade.measure(rows, "clean", pairs, idx, draw)
    assert group["pairs"] == 5 and group["methods"]["paired"]["pairs"] == 5
    assert group["methods"]["always"]["utility"]["value"] == 0.5
    assert group["methods"]["decline"]["utility"]["value"] == 0.5
    assert group["methods"]["paired"]["utility"]["value"] == 1.0
    errors = check.table(
        rows, "en", dict(n=10, families=len(idx), views={"clean": group})
    )
    assert len(errors) == 135 and not any(errors)
