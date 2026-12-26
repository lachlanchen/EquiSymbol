"""Checks on constructed pages and known small question outcomes only."""

import numpy as np
from research.page_rhythm import select, grade, project, recount
from research.page_rhythm import study as s
from equisymbol.visual_dialogue import page_rhythm


def test_no_look_at_keys():
    sample = {"stem": "天空是什麼顏色？", "options": ["藍色", "黑色", "紅色", "紫色"]}
    for reverse in (False, True):
        text = select.content(sample, reverse)
        assert text.count("\n") == 5
        for face in s.FACES:
            im = select.image(text, face)
            _, corridors = page_rhythm.analyse(im)
            pic, inverse, _ = page_rhythm.change(im, corridors)
            assert inverse.recover(pic).tobytes() == im.tobytes()
    assert select.content(sample, True).splitlines()[1] == "A. 紫色"
    for text, stop, value in [
        ("Ａ", "stop", 0),
        ("B.", "close", -1),
        ("b", "cap", -1),
        ("d", "stop", 3),
    ]:
        assert recount.accepted(text, stop) == value


def test_grouped_scores_and_paired_draws():
    good = dict(correct=1, positions=2, closed=1, cap=0, valid=1)
    bad = dict(good, correct=0)
    responses = []
    for flip in (0, 1):
        row = dict(answers={"text": good}, views={})
        for face in s.FACES:
            raw = face + "/raw"
            changed = face + "/forced"
            grid = face != "proportional"
            row["answers"].update({raw: bad if flip else good, changed: good})
            row["views"][face] = dict(
                paths=dict(raw=raw, forced=changed, automatic=changed if grid else raw),
                source_area=10,
                force_area=100,
                rotated=-1.0,
                decision=dict(
                    margin=1.0 if grid else -1.0,
                    positive=grid,
                    view="added" if grid else "unchanged",
                    size=[10, 10],
                ),
            )
        responses.append(row)
    scores, _, _ = grade.question_scores(responses * 192)
    boot = grade.paired(scores, np.repeat(s.SUBJECTS, 24))
    assert boot["grids/automatic-raw"]["ci"] == [1.0, 1.0]
    assert boot["proportional/automatic-raw"]["ci"] == [0.0, 0.0]


def test_slot_separation():
    rows = [
        dict(
            row=i,
            variants={
                "text": dict(ids=[132] * i + [5]),
                "pic": dict(ids=[33] * (i + 1)),
            },
        )
        for i in range(32)
    ]
    calls = project.batches(rows)
    assert sum(map(len, calls)) == 64 and all(1 <= len(b) <= 8 for b in calls)
    assert len({(c.i, c.key) for b in calls for c in b}) == 64
