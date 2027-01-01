from research.crossed_lessons.agreement import count, display


def test_complete_packet_comparison():
    assert display("subject", "A", "A")
    for args in (
        (None, "A", "A"),
        ("name", None, None),
        ("name", "A", "a"),
        ("name", "A", None),
    ):
        assert not display(*args)


def test_keep_consensus_errors_and_count_losses():
    def event(u, v, d):
        return dict(
            score=dict(first=u, via=v), packets=dict(first="S", via="T", direct=d)
        )

    rows = [
        event(0, 1, "T"),
        event(0, 0, "T"),
        event(1, 1, "T"),
        event(1, 0, "T"),
        event(1, 1, "V"),
    ]
    assert count(rows, True) == dict(
        shown=4,
        withheld=1,
        precision=0.25,
        complete=1,
        only_final=1,
        only_first=1,
        neither=1,
    )
    assert count(rows, False)["complete"] == 2
    assert count(rows[-1:], True)["precision"] is None


def test_error_descriptions_do_not_regrade_substrings():
    from research.crossed_lessons.misses import miss, normalize

    def classify(x):
        return miss(normalize(x), "london", "don", "oliver")

    assert [
        classify(x)
        for x in [
            None,
            "ＬＯＮＤＯＮ!",
            "Don",
            "Oliver",
            "Lond",
            "London 1",
            "Portsmouth",
        ]
    ] == ["empty", "exact", "other_fact", "subject", "shorter", "longer", "other"]
