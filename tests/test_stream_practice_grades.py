import pytest
from research.grade_stream_practice import verdict, hit, pairs


def test_complete_only():
    answer = {"stop": "eos", "bytes_ok": True, "surface": "pixels"}
    assert hit(answer, "pixels")
    for change in [{"bytes_ok": False}, {"stop": "cap"}, {"surface": "other"}]:
        assert not hit(answer | change, "pixels")


def test_separate_transfer_and_deployment_gate():
    observations = [
        dict(
            cluster=i,
            lang="en" if j % 2 == 0 else "zh",
            original=False,
            old=False,
            rehearsal=False,
            cursive=True,
            transfer=(i % 2 == 0),
            free=True,
            free_stop=True,
            old_stop=True,
        )
        for i in range(227)
        for j in range(10)
    ]
    result = verdict(observations, "cursive")
    assert result["registered"] and not result["teacher"]
    assert result["contrasts"]["free"]["interval"] == [1, 1]
    assert result["contrasts"]["teacher"]["losses"] == 1130
    assert result["by_language"]["zh"]["free"] == 1135
    with pytest.raises(ValueError):
        pairs(observations[:-1], "old", "free")
