"""The split guard must reject a recycled physical mask, including ambiguous labels."""

from collections import defaultdict
import pytest
from research.stream_cursive_sources import partition, allocate
from research.stream_jiezi_inventory import examine


def test_distinct_physical_spelling():
    a, b = (chr(0x4E00 + i) for i in range(2))
    s = partition(a)
    alt = next(t for t in ["Test", "Training", "Validation"] if t != s)
    bits = [
        (s, a, "same"),
        (alt, a, "same"),
        (s, a, "noise"),
        (s, b, "noise"),
        (s, a, "legible"),
        (s, a, "legible"),
        (alt, a, "independent"),
    ]
    rows = []
    marks = defaultdict(set)
    files = defaultdict(set)
    for section, key, ink in bits:
        rows.append(dict(split=section, label=key, mask=ink, blank=False))
        marks[ink].add(key)
        files[ink].add(section)
    report = allocate(rows, marks, files)
    assert [x["decision"] for x in rows] == ["cross_split"] * 2 + ["conflict"] * 2 + [
        "eligible",
        "duplicate",
        "other_partition",
    ]
    assert report[s]["labels"] == 1 and report[s]["multi"] == 0
    with pytest.raises(ValueError):
        partition(a + "\u200c")


def test_exact_git_lfs():
    text = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 17\n"
    assert examine(text) == ("a" * 64, 17, "lfs")
    with pytest.raises(ValueError):
        examine(text + b"more\n")
