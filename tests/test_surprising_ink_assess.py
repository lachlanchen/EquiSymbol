from research.surprising_ink import assess as r
import numpy as np


def test_full_sentence_partition():
    declined = dict(forced="g", output="x", offer=dict(site=2, address="C"))
    a = r.conditions("abD", "abC", "x", "g", declined, False, 2, list("abD"))
    b = r.conditions("abD", "abC", "x", "g", declined, True, 2, list("abD"))
    c = r.conditions("abD", "abD", "x", "x", declined, True, None, list("abD"))
    d = r.conditions("abD", "abF", "x", "other", declined, True, 2, list("abD"))
    summary = r.statistics(np.sum([a, b, c, d], axis=0))
    assert summary["accuracy"] == 0.25
    assert (
        summary["one"] == 3
        and summary["guess_site"] == 3
        and summary["guess_word"] == 2
    )
    assert summary["wrong"] == 1 and summary["miss"] == 1 and summary["false"] == 1
    assert (
        summary["f1"] == 1 / 3
        and summary["harmful"] == 1
        and summary["transcription"] == 0.25
    )
    e = r.conditions("abc", "abcd", None, None, None, True, None, None)
    assert r.statistics(e)["true"] == 0 and r.statistics(e)["misaligned"] == 1


def test_images_stay_together():
    rows = np.zeros((3, len(r.KEYS), len(r.COLUMNS)), dtype=np.int32)
    rows[:, :, r.COLUMNS.index("dirty")] = 1
    rows[:2, 0, r.COLUMNS.index("true")] = 1
    rows[:2, 0, r.COLUMNS.index("changed")] = 1
    pool = r.cluster(rows, ["a", "a", "b"])
    assert len(pool) == 2
    bs = r.bootstrap([pool], draws=500)
    assert set(bs[:, 0].round(3)) == {0, 0.8, 1}
    assert not np.any(bs[:, 1:])


def test_one_true_substitution():
    assert r.unique_substitution("己己", "已己") == 0
    assert r.unique_substitution("一二三", "一二三。") is None
    assert r.unique_substitution("一二三", "三二一") is None
    assert r.unique_substitution("一二", "一二") is None
