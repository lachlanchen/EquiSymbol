from pathlib import Path
import pytest
from research.surprising_ink import fetch, enrol, study as s


def test_paired_frames():
    assert enrol.frames() == 64
    assert list(enrol.pairs("木 日 月\t木 日 月\n在 北 斤\t在 北 京\n".encode())) == [
        (0, "木日月", "木日月"),
        (1, "在北斤", "在北京"),
    ]
    assert s.norm("Ａa!@甲 乙、1") == "aa甲乙1"
    for row in ["\n", "我 爱\t我们 爱", "甲\t乙\t丙"]:
        with pytest.raises(ValueError):
            list(enrol.pairs(row.encode()))


def test_guard():
    with pytest.raises(ValueError):
        s.load("enrol", "")
    with pytest.raises(ValueError):
        s.path("..")
    with pytest.raises(ValueError):
        fetch.archive("lemon_v2/missing.txt")
    with pytest.raises(ValueError):
        fetch.sealed("lemon_v2/new.txt", b"")
    with pytest.raises(ValueError):
        s.check({"../file": "x"}, Path("."))
