import numpy as np
from collections import Counter
from research.surprising_ink import prepare as d
from research.surprising_ink import study as s


def test_exact_veto_offset_and_nfkc():
    text = "".join(chr(0x6C00 + k) for k in range(70))
    guard = d.Veto(iter([text, "Tests_Ａ1Ｂ2", "abc", "中华一二三四五六"]))
    for i in range(len(text) - 23):
        assert guard.blocks("。".join(text[i : i + 24]))
        assert not guard.blocks(text[i : i + 23])
    assert guard.blocks(" abc Tests-A1b2! ")
    assert guard.blocks("前中华一二三四五六后")
    assert not guard.blocks(" abc " * 20)
    assert not d.Veto([]).blocks(text)


def test_windows_and_edges(tmp_path):
    assert not len(d.windows("蓝" * 15))
    assert not len(d.windows("a" * 44 + "蓝" * 20))
    assert len(d.windows("a" * 42 + "蓝" * 22)) == 1
    assert len(d.windows("蓝" * 79)) == 1
    assert d.windows("蓝" * 80)[-1][16] == d.EMPTY
    f = np.zeros(d.EMPTY + 1, dtype=np.int64)
    texts = ["字" * 19, "说" * 52 + "汉" * 25, "学" * 150, "abc" * 88]
    guard = d.Veto(["字" * 12])
    stats = {"small": d.collect(texts, guard, tmp_path, "small", f)}
    assert stats["small"]["excluded"] == 1
    assert f[ord("说")] == 52 and f[ord("汉")] == 12
    assert f[ord("学")] == 150
    chars = ["", "说", "汉", "学"]
    files, counts = d.compile_streams(tmp_path, chars, stats)
    s.check(files, tmp_path)
    arr = np.fromfile(tmp_path / "small.u16", "<u2").reshape(-1, s.MAXLEN)
    actual = Counter(
        (int(a), int(b)) for row in arr for a, b in zip(row, row[1:]) if b < len(chars)
    )
    assert counts["unigrams"] == 214 and counts["pairs"] == sum(actual.values()) == 210
    with np.load(tmp_path / "markov.npz") as m:
        assert list(m["un"]) == [0, 52, 12, 150]
        assert m["bi"][2, 3] == 0
        assert all(m["bi"][k] == v for k, v in actual.items())


def test_alphabet_glyphs():
    freq = np.zeros(d.EMPTY + 1, np.int64)
    for n, ch in enumerate(" 流水看人中A河语风学"):
        freq[ord(ch)] = 50 - n
    names, body, rejections = d.alphabet(freq, limit=8)
    assert names[1] == "流" and body.shape == (2, 8, 20, 20)
    assert rejections["unavailable"] >= 1
    for a in range(8):
        for b in range(8):
            if a != b:
                assert not np.array_equal(body[0, a], body[1, b])
