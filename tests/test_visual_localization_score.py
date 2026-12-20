import numpy as np
from research.visual_localization import score as s


def test_physical_rule():
    gold = [[0, 0, 20, 6], [27, 2, 34, 8], [45, 4, 59, 10]]
    pred = [[0, 0, 10, 6], gold[1], gold[2], gold[1]]
    assert s.location_matches(pred, gold, [(0, 2), (2, 3)]) == {(0, 2), (2, 3)}
    pred[0][2] = 9
    assert s.location_matches(pred, gold, [(0, 2)]) == set()
    assert s.location_matches([], gold, [(2, 3)]) == set()
    assert s.location_matches(pred, gold, [(1, 2)]) == {(1, 2), (3, 4)}
    assert s.first_disjoint([[(0, 1), (5, 6)], [], [(4, 7)], [(0, 3)]]) == (2, 3)
    assert s.first_disjoint([[(0, 1)], [(0, 8)]]) is None


def test_distinct_spelling_and_location():
    words = ["Where?", "East", "West", "East"]
    truth = dict(
        words=words, rectangles=[[10 * i, 0, 10 * i + 10, 11] for i in range(4)]
    )

    def request(i, word):
        def choice(name):
            j = 1 if name == "geometry" else i
            return dict(
                start=j, end=j + 1, uncertain=[], spelling="East" if j != 2 else "We t"
            )

        results = {v: {k: choice(k) for k in s.gen.ARMS} for v in s.VIEWS}
        return dict(
            id=i, question=s.gen.digest(word.encode()), print="foo", results=results
        )

    page = dict(
        page=3,
        document="P",
        index=2,
        source="s",
        boxes=truth["rectangles"],
        queries=[request(1, "Where one?"), request(2, "Where two?")],
    )
    refs = [
        dict(
            question=f"Where {name}?",
            questionId=i,
            answers=[words[i]],
            ucsf_document_id="P",
        )
        for i, name in enumerate(["one", "two"], 1)
    ]
    rows = list(s.regional(page, truth, refs))
    assert [v["locations"] for v in rows] == [2, 1]
    assert s.pair_statistics(rows)["visual_typed"]["both"] == 1
    assert s.totals(rows)["visual_pictured"]["right_region_different_spelling"] == 1
    summary = s.summary(rows, "location", exchange=True, draws=100)
    assert summary["values"]["visual_pictured_minus_exchanged_pictured"]["ci"] == [
        1.0,
        1.0,
    ]
    assert summary["values"]["visual_pictured_minus_geometry_pictured"]["mean"] == 0.5


def test_document_resampling():
    # Two pages from one document always travel together.
    matrix = np.array([[1.0, 0], [1.0, 2], [0.0, 1.0]])
    got = s.intervals(["a", "a", "b"], matrix, 123)
    ix = np.random.default_rng(s.SEED).integers(2, size=(123, 2))
    expected = np.stack(
        [
            matrix[
                np.concatenate(
                    [np.array([0, 1]) if j == 0 else np.array([2]) for j in q]
                )
            ].mean(0)
            for q in ix
        ]
    )
    assert np.allclose(got, np.percentile(expected, [2.5, 97.5], axis=0).T)
    assert got[1] == [1.0, 1.0]


def test_keep_both_gates():
    where = dict(values={})
    other = dict(values={})
    for view in s.VIEWS:
        where["values"]["visual_" + view] = dict(mean=0.5)
        where["values"]["predictive_" + view] = dict(mean=0.5)
        where["values"]["predictive_" + view + "_minus_visual_" + view] = dict(
            ci=[0, 0.03]
        )
        for base in ("geometry", "exchanged"):
            other["values"]["visual_" + view + "_minus_" + base + "_" + view] = dict(
                ci=[0.1, 0.3]
            )
    assert s.decision(where, other, where)["passed"]
    assert not s.decision(where, other, where)["predictive_gain"]
    other["values"]["visual_typed_minus_geometry_typed"]["ci"][0] = 0
    assert not s.decision(where, other, where)["passed"]
