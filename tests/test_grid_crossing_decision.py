"""Exercise decisions and the different denominator of the new cohort."""

from research.grid_crossing import emit, grade, study


def example(n):
    labels = []
    for i in range(256 + n):
        key = "en-a" if i < 128 else "zh-b"
        for view in [
            *(emit.e.VIEW if i < 256 else []),
            *(emit.sheets.STYLES if i >= 128 else []),
        ]:
            for arm in study.ALL:
                for swapped in [True, False] if i >= 256 else [False]:
                    hit = not swapped and (i < 256 or arm in {"cover", "cross"})
                    turn = dict(
                        delivered=True,
                        exact=hit,
                        readable=True,
                        f1=float(hit),
                        learned=False,
                    )
                    labels.append(
                        dict(
                            i=i,
                            key=key,
                            view=view,
                            trial=arm + ("_other" if swapped else ""),
                            marks=3,
                            edits=0 if hit else 1,
                            seconds=0.02,
                            opened=0.01,
                            both=hit,
                            changed=False,
                            events=[turn, turn],
                        )
                    )
    return labels


def test_fresh_support_and_size_control():
    n = 51
    rows = example(n)
    assert len(rows) == emit.total(n + 256)
    summary, delta = grade.summarize(rows)
    rule = grade.decide(summary, delta)
    assert rule["qualified"] and rule["coverage"]
    assert not rule["interaction"] and rule["candidate"] == "cover"
    assert delta["fresh"]["cover-repeat"]["exact"] == [1, 1, 1]
    assert delta["fresh"]["cross-cover"]["edit_reduction"] == [0, 0, 0]
    assert summary["zh"]["cover"]["all"]["answers"] == 512
    summary["fresh"]["hands"]["all"]["answers"] = 47 * 4
    assert grade.decide(summary, delta)["candidate"] is None
