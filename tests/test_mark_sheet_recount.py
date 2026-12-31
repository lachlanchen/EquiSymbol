from research.mark_sheet.check import measure, decide
import pytest


def test_clock():
    archive = [dict(record=i, files={"answer.eqg": str(i)}) for i in range(587)]
    arms = ["original", "lifted", "fresh", "sheet"]
    rolls = []
    for sample in range(8):
        t = sample % 4
        j = 18 + 64 * (sample // 2) + 4 * (sample % 2)
        offset = 75 + 2 * (j - 16)
        origin = arms[t:] + arms[:t]
        for trial, row in enumerate([origin, origin[::-1]]):
            for k in row:
                rolls.append(
                    dict(
                        j=j,
                        sample=sample,
                        trial=trial,
                        model=k,
                        opened=0.1,
                        cumulative=[1, 1.2 if k == "sheet" else 1.8],
                        stored=int(k == "sheet"),
                        answers=[x.copy() for x in archive[offset : offset + 2]],
                    )
                )

    def report():
        parent = dict(exact=587, questions=587, cold=True, unknown=True)
        return decide(
            dict(english=parent, cited={**parent, "timing": measure(rolls, archive)})
        )

    assert all(report().values())
    rolls[3]["answers"][0]["record"] = 999
    assert not report()["clock_all"]
    rolls[3]["j"] += 1
    with pytest.raises(AssertionError):
        report()
