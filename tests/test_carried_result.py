from copy import deepcopy

from research.carried_answer import grade, verify


def example(i):
    def arm(a):
        first = i != 1 and a
        final = i != 3 and a
        return dict(
            score=dict(
                zip(
                    grade.SCORES,
                    map(
                        int,
                        [
                            first,
                            final,
                            0,
                            0,
                            final,
                            first * final,
                            final,
                            final and not first,
                            True,
                            True,
                        ],
                    ),
                    strict=True,
                )
            ),
            actions={k: "quote" for k in grade.emit.ACTIONS},
        )

    return dict(i=i, fields=dict(incoming=arm(False), carry=arm(True)))


def test_aggregate_and_recount():
    inputs = [example(i) for i in range(80)]
    report = grade.summary(inputs)
    assert report["table"]["carry"]["pairs"] == dict(via=39, direct=39, both=38)
    assert report["table"]["carry"]["bypassed"] == 1
    assert verify.approved(report) and all(grade.decision(report).values())
    cases = [
        {a: (s["score"], s["actions"]) for a, s in r["fields"].items()} for r in inputs
    ]
    assert verify.independent(cases, report) == 10
    for k in ("bare", "exchanged", "direct"):
        fail = deepcopy(report)
        fail["contrasts"]["carry_via_" + k]["ci"][0] = -0.03 if k == "direct" else 0
        assert not verify.approved(fail) and not all(grade.decision(fail).values())
    report["table"]["carry"]["both"] = 40
    assert not verify.approved(report) and not all(grade.decision(report).values())


def test_abstentions_and_final_alias():
    row = dict(
        event=dict(response=dict(output=dict(text="B", packet="bb"), operation="quote"))
    )
    hits = dict(
        first=dict(error="camera"),
        via=row,
        direct=dict(event=dict(response=None)),
        exchanged=row,
        bare=dict(error="insertion"),
    )
    aa = grade.one({k: dict(a=v) for k, v in hits.items()}, "a", [{"c"}, {"b", "bee"}])
    assert (
        aa["score"]["via"] == 1 and aa["score"]["both"] == aa["score"]["changed"] == 0
    )
    assert (
        aa["score"]["bypassed"] == 1
        and aa["score"]["direct"] == aa["score"]["exchanged"] - 1 == 0
    )
