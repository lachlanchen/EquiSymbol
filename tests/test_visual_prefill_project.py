import pytest
from research.visual_prefill import project as p


def test_fixed_microbatches_and_second_pass():
    turns = [
        dict(
            student=dict(ids=[3] * (100 + i)),
            teacher=dict(ids=[4] * (500 - 2 * i)),
            y=list(range(1 + i)),
        )
        for i in range(128)
    ]
    plan = p.plan(turns)
    assert plan == p.plan(turns)
    for seq in p.epochs(len(plan)):
        all_ids = []
        for b in seq:
            groups = plan[b]
            assert sum(len(g) for g in groups) == 16
            for block in groups:
                s = p.learn.size([turns[i] for i in block])
                assert s.scores <= 384 and len(block) * max(s.teacher, s.width) <= 4096
                all_ids.extend(block)
        assert sorted(all_ids) == list(range(128))
    assert p.epochs(1024)[0] != p.epochs(1024)[1]
    with pytest.raises(ValueError):
        p.plan(turns[1:])
    turns[0]["y"] = [4] * 385
    with pytest.raises(ValueError):
        p.plan(turns)


def test_two_views_from_real_typesetter():
    x = dict(text="We study mathematical notation.\n汉字与数学。", damage=8)
    r = p.held([x], [])
    plain, second = next(r), next(r)
    assert plain[0] != second[0] and plain[1] == second[1] and plain[-1] != second[-1]
    assert p.ink.photo(plain[-1]).width >= 64
