from research import stream_excerpt_replay as review
from research import grade_stream_excerpts as grade


def test_entire_two_request_table(monkeypatch):
    rows = []
    for arm in review.WHICH:
        for topic in ("history", "order", "dev", "test"):
            hist = topic in ("history", "order")
            for selection in grade.POLICIES if topic == "history" else grade.POLICIES[:2]:
                for i in range(12):
                    for j in range(4 if hist else 2):
                        correct = (i + j) % 5 != 0 if arm == "prior" else selection != "donor" and i != 2
                        if selection == "moved" and arm == "continued" and i == 3:
                            correct = False
                        rows.append(
                            dict(
                                cohort=topic,
                                arm=arm,
                                question=4 * i + j,
                                selection=selection,
                                family=i,
                                language=j // 2 if hist else j % 2,
                                task=j % 2,
                                prior=i % 3 != 0,
                                clipped=i % 2 == 0,
                                pictures=i % 4 + 1,
                                collection="group-" + str(i % 3),
                                grade=dict(main=correct, title=True),
                            )
                        )
    metrics = grade.summarize(rows)
    checks, intervals, accepted = review.check(rows, metrics)
    assert not accepted and not grade.can_serve(metrics)["eligible"]
    assert checks > 50 and intervals > 30
    rows[0]["grade"]["main"] = not rows[0]["grade"]["main"]
    import pytest

    with pytest.raises(AssertionError):
        review.check(rows, metrics)


def test_matching_line_and_clip():
    s = dict(
        head="山",
        tone=dict(body="shān"),
        origin=dict(body="A peak.", section=2),
        meaning=dict(body="mountain", section=1),
        clipped=False,
        pictures=["1"],
        prior=True,
    )
    seed = dict(
        arm="continued",
        cohort="history",
        question=2,
        family=0,
        task=0,
        language=1,
        selection="given",
        clipped=False,
        pictures=1,
        prior=True,
    )
    for words in (
        "山 sha\u0304n\nmountain [1]",
        "山 shān\nmountain [1]\nA peak. [2]",
        "山 shānzi\nmountain [1]",
        "山 shān\nmountain [1]\n[G0]",
    ):
        answer = dict(stop="eos", raw=words, valid=True, images=["1"])
        row = dict(**seed, grade=grade.history(s, 0, answer, True))
        review.inspect(row, None, answer, ([s], [], [], []))
