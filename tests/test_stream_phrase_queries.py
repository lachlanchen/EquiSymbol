"""Selection rules assign labels outside inference."""

from research.stream_phrase_queries import literal
from research.stream_phrase_panel import revised


def test_evidence_label():
    for z, q, w in [
        ("en", "What does the word Alpha mean?", "Alpha"),
        ("en", "dEfInE water", "water"),
        ("zh", "请问，蕾的读音？", "蕾"),
        ("zh", "cool是什么意思", "cool"),
        ("zh", "英文 test怎么读", "test"),
    ]:
        word, i, _ = literal(z, q)
        assert word == q[i : i + len(w)] == w
    for z, q in [
        ("en", "what does an example mean?"),
        ("zh", "两个词有什么区别"),
        ("en", "what does he mean by this"),
        ("en", "define A or B."),
        ("en", "define this\n"),
    ]:
        assert literal(z, q) is None


def test_title_contrast():
    for i in range(32):
        x = revised(i, "甲", ("oracle", "seal"), "pot", "乙")
        assert "甲" in x["direct"] and "pot" in x["english"]
        assert x["first"] != x["last"] and all(all(c in x[k] for c in "甲乙") for k in ("first", "last"))
        assert len(set(x.values())) == len(x)
