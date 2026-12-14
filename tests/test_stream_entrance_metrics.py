from research.grade_stream_entrance import qualify, interval
from research.emit_stream_entrance import fields
from research.stream_reply_roster import reading, translation


def fake():
    t = {}
    for lang in ("en", "zh"):
        t["read/" + lang] = dict(
            arms={
                k: dict(both=3 if k == "hard" else 2 if k == "hard-swapped" else 6)
                for k in ("field", "hard", "mean", "hard-swapped", "mean-swapped")
            }
        )
        t["translate/" + lang] = dict(
            arms={
                k: dict(chrf=0.6 if "swapped" in k else 0.8 if k == "field" else 0.78)
                for k in ("field", "hard", "mean", "hard-swapped", "mean-swapped")
            }
        )
    return t


def test_equal_score_exchange_fails_and_margins_inclusive():
    m = fake()
    assert qualify(m)["option"] == "hard"
    m["translate/zh"]["arms"]["hard"]["chrf"] -= 0.000001
    r = qualify(m)
    assert r["option"] is None and not r["checks"]["mean"]["tests"]["en-questions"]
    assert not r["checks"]["hard"]["tests"]["zh-translation"]


def test_all_fields():
    for lang in ("en", "zh"):
        for src, q in [("multiple\\nquestions?", "⓪"), ("路标呢？", "在哪？"), (" 天", " 什么时候？")]:
            assert "".join(fields("read", lang, src, q)) == reading(src, q, lang)
            assert "".join(fields("translate", lang, src, "")) == translation(src, lang)


def test_paired_delta():
    assert interval([0, -1, 0, 1, 0])["delta"] == 0.0
    assert interval([1, 1, 1, 1])["ci"] == [1.0, 1.0]
