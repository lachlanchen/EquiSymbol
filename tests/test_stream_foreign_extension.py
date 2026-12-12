import pytest
from research.stream_foreign_extension import split, STUDY
from research.grade_stream_foreign_extension import summarise, SYSTEMS


def test_disjoint_identity_blocks():
    cases = [
        dict(
            id=4 * i + j,
            cluster=i // 20,
            group=i,
            language="zh" if i % 2 else "en",
            task="hand",
            variant=key,
        )
        for i in range(980)
        for j, key in enumerate(STUDY["hand"])
    ]
    old, new = split(cases, range(512))
    assert not set(old) & set(new) and len(old) == 512 and len(new) == 3408
    with pytest.raises(ValueError):
        split(cases, range(513))
    with pytest.raises(ValueError):
        split(cases[:-1], range(512))


def test_changing_the_question_means_a_different_target():
    rows = []
    for i in range(6):
        for j, k in enumerate(("different", "exchange")):
            scores = {}
            for name in SYSTEMS:
                hit = name == "direct"
                scores[name] = dict(
                    ending=True, hit=hit, surface=str(j if hit else 2), old=hit and j == 0
                )
            rows.append(dict(group=i, variant=k, cluster=i, lang="en" if i % 2 else "zh", scores=scores))
    value = summarise(rows)
    assert value["performance"]["direct"]["both"] == 6 and value["advantage"]
    assert value["comparisons"]["old_on_change"]["interval"] == [1.0, 1.0]
    for row in rows:
        if row["variant"] == "exchange":
            row["scores"]["direct"].update(hit=False, old=True, surface="0")
    assert not summarise(rows)["advantage"]
