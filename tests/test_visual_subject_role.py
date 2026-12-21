from itertools import product
import pytest
import math
from research.visual_subject_role import paper as p, qualify as q, test_frames as f
from equisymbol.visual_dialogue import ink
from research.visible_subject import questions


def test_only_unique_visible_subjects():
    x = [
        dict(text="Why is 月 written this way?"),
        dict(text="日与日"),
        dict(text="Which of those?"),
    ]
    selected = q.decisions(x, [[0, "月", "form"]])
    assert q.counts(selected)["types"] == 1 and selected[0]["at"] == 7
    for bad in (
        [[0, "Z", "form"]],
        [[0, "日", "form"]],
        [[1, "日", "form"]],
        [[0, "月", "form"]] * 2,
    ):
        with pytest.raises(ValueError):
            q.decisions(x, bad)


def test_mark_response_and_wrap():
    line = "一二三四五六七八九十" * 4 + "甲乙丙"
    im, (first, last) = p.render(line, (40, 42), False, 0)
    assert ink.visual_hash(im) == ink.visual_hash(ink.snapshot(line))
    assert first[1] == last[1] and first[1] > 67 and last[0] > first[0]
    again, (a, b) = p.render(line.replace("甲", "水"), (40, 42), False, 0)
    assert [a, b] == [first, last] and ink.visual_hash(im) != ink.visual_hash(again)
    for damage in (1, 16, 31):
        _, (a, b) = p.render(line, (40, 42), True, damage)
        assert math.dist(a, b) > 44


def test_directed_cues():
    held = set(x for pair in questions.EN + questions.ZH for x in pair)
    assert len(f.EN) == len(f.ZH) == 16
    seen = set()
    for pair, serif in product(f.EN + f.ZH, (True, False)):
        assert len(set(pair)) == 2 and not held.intersection(pair)
        for frame in pair:
            for a, b in ("大小", "小大"):
                line, xy = p.fill(frame, (a, b))
                assert line[xy[0]] == a and line[xy[1]] == b
                assert (line, serif) not in seen and ink.supported(line, serif)
                seen.add((line, serif))
