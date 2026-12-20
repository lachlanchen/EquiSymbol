"""Physical pairing and minibatch geometry, without the corpus."""

import numpy as np
import pytest

from research.paired_meaning import course as c


def encode(items):
    return np.array([ord(z) for z in items], dtype="<i4")


def examples(translations):
    end = c.data.END
    requests = []
    answers = []
    for en, zh in translations:
        h = c.raw.key(c.raw.key(c.raw.norm(en)) + c.raw.key(c.raw.norm(zh)))
        for i, (lang, src, answer) in enumerate([("en", zh, en), ("zh", en, zh)]):
            req = c.raw.prompt(lang, src, h[i])
            requests.append(np.r_[end + 1, end + 2, encode(req), end, end + 3])
            answers.append(np.r_[encode(answer), end])

    def pack(rows):
        result = np.full((len(rows), max(map(len, rows)) + 8), end + 15, dtype="<i4")
        for i, v in enumerate(rows):
            result[i, : len(v)] = v
        return result

    items = np.zeros(len(requests), dtype=c.data.ITEM)
    items["s"] = list(map(len, requests))
    items["t"] = list(map(len, answers))
    return pack(requests), pack(answers), items


def test_partner():
    x, y, items = examples(
        [("Two seals.", "两个印章。"), ("A boat on the river.", "江上的船。")]
    )
    c.paired(x, y, items)
    y[0, 0] = ord("J")
    with pytest.raises(ValueError, match="Partner"):
        c.paired(x, y, items)
    x[2, 0] = c.data.END
    with pytest.raises(ValueError, match="boundaries"):
        c.paired(x, y, items)
    with pytest.raises(ValueError, match="Unpaired"):
        c.paired(x[1:], y[1:], items[1:])


def fixture():
    p = c.sched.SOURCES.index("parallel")
    a = c.sched.SOURCES.index("illustrated")
    active = 1025
    ordinary = 33
    n = 6 * active + ordinary + 5
    kinds = np.array([p] * (active * 6) + [0] * ordinary + [a] * 5, dtype=np.uint8)
    labels = np.array(
        [k for k in range(1, 7) for _ in range(active)] + [0] * (ordinary + 5),
        dtype=np.uint8,
    )
    shapes = np.full(n, 46, dtype=np.uint16)
    outputs = shapes.copy()
    # A long target may only need a few lifting decisions.
    outputs[::128] = 99
    sheet = c.sched.Sheet(shapes, outputs, np.full(n, 5, dtype=np.uint16), kinds)
    return sheet, labels


def test_course():
    sheet, tags = fixture()
    group = sheet.groups()
    idx, profile = c.selection(sheet, group, tags)
    plan, extra = c.table(sheet, tags, idx, group)
    z = c.check_course(sheet, tags, idx, plan, extra)
    assert z["requests"] == {name: [1025, 1025] for name in c.NAMES}
    assert z["compared"] + z["tiny"] == 6 * 1025
    assert z["compared"] > 0
    assert profile["illustrated"]["requests"] == 1
    assert plan.describe()["padding_rows"] > 0
    again = c.table(sheet, tags, idx, group)
    assert c.identify(plan, extra) == c.identify(*again)
    assert max(c.stress(plan, extra).values()) < len(extra)
    broken = extra.copy()
    broken["target"][broken["target"] > 0] = 6
    with pytest.raises(AssertionError):
        c.check_course(sheet, tags, idx, plan, broken)


def test_deny_single_sided_labels():
    sheet, tags = fixture()
    tags[12] = 0
    with pytest.raises(AssertionError):
        c.selection(sheet, sheet.groups(), tags)
