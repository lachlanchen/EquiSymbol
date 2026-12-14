import itertools
import numpy as np
from research.check_stream_translation_drift import runs, histories, summarize


def brute(seq):
    matches = []
    for j in range(1, len(seq) + 1):
        for d in range(1, 17):
            size = max(16, 4 * d)
            if size > j:
                continue
            s = seq[j - size : j]
            if s[d:] == s[:-d]:
                matches.append((j, d, j - size, len(set(s)) > 1))
    return matches


def test_check_exact_runs():
    rng = np.random.default_rng(80290)
    strings = ["", "a" * 15, "a" * 16, "abcdef" * 4 + " ", "abcd" * 4 + "a", "aaaaaaaa" + "b" * 22]
    for d in range(1, 19):
        for k in (2, 8):
            data = rng.integers(0, k, size=d).tolist()
            for p, q in itertools.product(([], [0]), ([], [-1])):
                strings.append(p + data * 17 + q)
    for s in strings:
        got = runs(s)
        matched = brute(s)
        assert (got["first"], got["period"], got["begin"]) == (
            matched[0][:3] if matched else (None, None, None)
        )
        assert got["suffix"] == bool(matched and matched[-1][0] == len(s))
        assert got["varied"] == any(x[-1] for x in matched)


def test_different_ink_same_readback():
    raw = "abcd" * 40
    ink = [(2, 2, bytes([i]) * 16) for i in range(len(raw))]
    result = histories(dict(raw=raw, cells=len(ink)), ink, raw[:18], "xy", "z")
    assert result["patterns"]["image"]["first"] is None
    assert result["patterns"]["text"]["first"] == 16
    assert result["patterns"]["text"]["varied"]
    assert result["patterns"]["image"]["front"] == 1
    assert result["scores"]["detected"]["length"] == 15
    assert result["scores"]["oracle"]["hit"] == 1


def test_exact_matched_sample_and_empty():
    rows = []
    for i, raw in enumerate(["", "你好" * 16, "a a"]):
        item = histories(dict(raw=raw, cells=len(raw)), list(raw), "你好", "wrong", "")
        rows.append(
            dict(
                unit=str(i),
                actual="limit",
                ended=0,
                native_ended=0,
                actions=len(raw),
                drawn=len(raw),
                low=0,
                other=0,
                **item,
            )
        )
    r = summarize(rows)
    assert r["n"] == 3 and r["longer"] == 2
    assert r["repetition"]["image"]["detected"] == 1
    assert r["prefixes"]["whole"]["over_whole"]["delta"] == 0
